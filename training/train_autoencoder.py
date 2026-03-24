#!/usr/bin/env python3
"""
Fall Detection - 1D CNN Autoencoder: Model Architecture & Training
===================================================================
Member 2 deliverable.

Builds a 1D CNN autoencoder that learns to reconstruct normal IMU
motion patterns (sitting, walking). Falls manifest as high
reconstruction error (anomalies). Designed for deployment on
Arduino Nano 33 BLE (256KB flash, 32KB RAM).

Uses preprocessed data from Member 1's pipeline (data/processed/).

Outputs written to model_output/:
  fall_detection_model.keras  - trained Keras model
  training_history.json       - epoch-by-epoch loss values
  training_curves.png         - loss plot (train & val)
  threshold.json              - anomaly threshold + error statistics
  error_distribution.png      - reconstruction error histogram
  model_summary.txt           - architecture summary

Usage:
  python training/train_autoencoder.py
"""

import json
import sys
from pathlib import Path

import numpy as np

# Suppress TF info/warning logs before import
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Configuration ─────────────────────────────────────────────────────────────

ROOT       = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "model_output"

WINDOW_SIZE = 50        # timesteps per window (2.5 s at 20 Hz)
N_FEATURES  = 7         # Accel X/Y/Z, Gyro X/Y/Z, Accel_Mag

# Architecture
FILTERS = (16, 8, 4)    # encoder filter counts (decoder mirrors)
KERNELS = (7, 5, 3)     # kernel sizes per encoder stage

# Training
EPOCHS        = 50
BATCH_SIZE    = 32
LEARNING_RATE = 1e-3
RANDOM_SEED   = 42

# Anomaly threshold
THRESHOLD_PERCENTILE = 99


# ── Model Architecture ───────────────────────────────────────────────────────

def build_autoencoder(
    window_size=WINDOW_SIZE,
    n_features=N_FEATURES,
    filters=FILTERS,
    kernels=KERNELS,
):
    """
    1D CNN Autoencoder for IMU anomaly detection.

    Architecture (default filters=16,8,4  kernels=7,5,3):

        Input (50 x 7)
          -> Conv1D(16, k=7) -> BatchNorm -> MaxPool(2)   [50 -> 25]
          -> Conv1D(8,  k=5) -> BatchNorm -> MaxPool(2)   [25 -> 12]
          -> Conv1D(4,  k=3)                               [bottleneck]
          -> UpSample(2) -> Conv1D(8, k=5) -> BatchNorm   [12 -> 24]
          -> UpSample(2) -> Conv1D(16,k=7) -> BatchNorm   [24 -> 48]
          -> ZeroPad to match input length                 [48 -> 50]
          -> Conv1D(7, k=1)                                [output]

    Returns a compiled-ready keras.Model (not yet compiled).
    """
    inputs = layers.Input(shape=(window_size, n_features), name="input")

    # ── Encoder ──────────────────────────────────────────────────────────
    x = layers.Conv1D(
        filters[0], kernels[0], padding="same", activation="relu", name="enc_conv1"
    )(inputs)
    x = layers.BatchNormalization(name="enc_bn1")(x)
    x = layers.MaxPooling1D(pool_size=2, name="enc_pool1")(x)

    x = layers.Conv1D(
        filters[1], kernels[1], padding="same", activation="relu", name="enc_conv2"
    )(x)
    x = layers.BatchNormalization(name="enc_bn2")(x)
    x = layers.MaxPooling1D(pool_size=2, name="enc_pool2")(x)

    # Bottleneck
    x = layers.Conv1D(
        filters[2], kernels[2], padding="same", activation="relu", name="bottleneck"
    )(x)

    # ── Decoder ──────────────────────────────────────────────────────────
    x = layers.UpSampling1D(size=2, name="dec_up1")(x)
    x = layers.Conv1D(
        filters[1], kernels[1], padding="same", activation="relu", name="dec_conv1"
    )(x)
    x = layers.BatchNormalization(name="dec_bn1")(x)

    x = layers.UpSampling1D(size=2, name="dec_up2")(x)
    x = layers.Conv1D(
        filters[0], kernels[0], padding="same", activation="relu", name="dec_conv2"
    )(x)
    x = layers.BatchNormalization(name="dec_bn2")(x)

    # Adaptive padding/cropping to restore original temporal dimension.
    # MaxPool(2) twice:  T -> T//2 -> T//4 (floor division)
    # UpSample(2) twice: T//4 -> T//4*2 -> T//4*4
    # For T=50: 50->25->12->24->48, need +2 padding.
    decoded_len = (window_size // 2 // 2) * 4
    diff = window_size - decoded_len
    if diff > 0:
        pad_left = diff // 2
        pad_right = diff - pad_left
        x = layers.ZeroPadding1D(padding=(pad_left, pad_right), name="dec_pad")(x)
    elif diff < 0:
        crop = -diff
        crop_left = crop // 2
        crop_right = crop - crop_left
        x = layers.Cropping1D(cropping=(crop_left, crop_right), name="dec_crop")(x)

    # Output reconstruction (linear activation — data is z-score normalized)
    outputs = layers.Conv1D(
        n_features, kernel_size=1, padding="same", name="output"
    )(x)

    model = keras.Model(inputs, outputs, name="fall_detection_autoencoder")
    return model


# ── Training ──────────────────────────────────────────────────────────────────

def main():
    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load preprocessed data ────────────────────────────────────────
    print("=" * 62)
    print("STEP 1 — Loading preprocessed data")
    print("=" * 62)

    if not (DATA_DIR / "X_train.npy").exists():
        sys.exit(
            f"ERROR: {DATA_DIR / 'X_train.npy'} not found.\n"
            "Run preprocessing/preprocess.py first."
        )

    X_train = np.load(DATA_DIR / "X_train.npy")
    X_val   = np.load(DATA_DIR / "X_val.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    y_val   = np.load(DATA_DIR / "y_val.npy")

    print(f"  X_train : {X_train.shape}  (dtype={X_train.dtype})")
    print(f"  X_val   : {X_val.shape}  (dtype={X_val.dtype})")
    print(f"  y_train : sitting={int((y_train==0).sum())}, walking={int((y_train==1).sum())}")
    print(f"  y_val   : sitting={int((y_val==0).sum())}, walking={int((y_val==1).sum())}")

    # ── 2. Build model ───────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("STEP 2 — Building autoencoder")
    print("=" * 62)

    model = build_autoencoder()
    model.summary()

    # Save architecture summary to file
    with open(OUTPUT_DIR / "model_summary.txt", "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"))
        f.write(f"\nTotal parameters: {model.count_params():,}\n")
        f.write(f"Filters: {FILTERS}\n")
        f.write(f"Kernels: {KERNELS}\n")
        f.write(f"Window size: {WINDOW_SIZE}\n")
        f.write(f"Features: {N_FEATURES}\n")

    # ── 3. Compile ───────────────────────────────────────────────────────
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
    )

    # ── 4. Callbacks ─────────────────────────────────────────────────────
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # ── 5. Train (input = target for autoencoder) ────────────────────────
    print("\n" + "=" * 62)
    print("STEP 3 — Training")
    print("=" * 62)

    history = model.fit(
        X_train, X_train,                           # autoencoder: reconstruct input
        validation_data=(X_val, X_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    # ── 6. Save model ───────────────────────────────────────────────────
    model_path = OUTPUT_DIR / "fall_detection_model.keras"
    model.save(model_path)
    print(f"\nModel saved -> {model_path}")

    # ── 7. Save training history ─────────────────────────────────────────
    history_data = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }
    with open(OUTPUT_DIR / "training_history.json", "w") as f:
        json.dump(history_data, f, indent=2)

    # ── 8. Plot training curves ──────────────────────────────────────────
    print("\n" + "=" * 62)
    print("STEP 4 — Generating plots")
    print("=" * 62)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(history.history["loss"]) + 1)

    # Loss curves
    axes[0].plot(epochs_range, history.history["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs_range, history.history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Learning rate schedule
    lr_key = "lr" if "lr" in history.history else "learning_rate"
    if lr_key in history.history:
        axes[1].plot(
            epochs_range, history.history[lr_key],
            label="Learning Rate", color="green", linewidth=2,
        )
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Learning Rate")
        axes[1].set_title("Learning Rate Schedule")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_yscale("log")
    else:
        # Zoomed view of final epochs
        n = len(history.history["loss"])
        start = max(0, n - 20)
        axes[1].plot(range(start + 1, n + 1), history.history["loss"][start:], label="Train", linewidth=2)
        axes[1].plot(range(start + 1, n + 1), history.history["val_loss"][start:], label="Val", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("MSE Loss")
        axes[1].set_title("Loss (Last 20 Epochs)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    curves_path = OUTPUT_DIR / "training_curves.png"
    plt.savefig(curves_path, dpi=150)
    plt.close()
    print(f"  Training curves -> {curves_path}")

    # ── 9. Compute anomaly threshold ─────────────────────────────────────
    print("\n" + "=" * 62)
    print("STEP 5 — Computing anomaly threshold")
    print("=" * 62)

    # Per-sample reconstruction MSE on training data
    train_pred = model.predict(X_train, verbose=0)
    train_mse  = np.mean((X_train - train_pred) ** 2, axis=(1, 2))

    # Per-sample reconstruction MSE on validation data
    val_pred = model.predict(X_val, verbose=0)
    val_mse  = np.mean((X_val - val_pred) ** 2, axis=(1, 2))

    threshold = float(np.percentile(train_mse, THRESHOLD_PERCENTILE))

    # Save threshold and statistics
    threshold_data = {
        "threshold": threshold,
        "percentile": THRESHOLD_PERCENTILE,
        "train_mse_mean":   float(np.mean(train_mse)),
        "train_mse_std":    float(np.std(train_mse)),
        "train_mse_min":    float(np.min(train_mse)),
        "train_mse_max":    float(np.max(train_mse)),
        "train_mse_median": float(np.median(train_mse)),
        "train_mse_p90":    float(np.percentile(train_mse, 90)),
        "train_mse_p95":    float(np.percentile(train_mse, 95)),
        "train_mse_p99":    float(np.percentile(train_mse, 99)),
        "train_mse_p99_5":  float(np.percentile(train_mse, 99.5)),
        "val_mse_mean":     float(np.mean(val_mse)),
        "val_mse_std":      float(np.std(val_mse)),
    }

    threshold_path = OUTPUT_DIR / "threshold.json"
    with open(threshold_path, "w") as f:
        json.dump(threshold_data, f, indent=2)

    print(f"  Threshold (p{THRESHOLD_PERCENTILE}): {threshold:.6f}")
    print(f"  Train MSE  — mean: {np.mean(train_mse):.6f}, std: {np.std(train_mse):.6f}")
    print(f"  Val   MSE  — mean: {np.mean(val_mse):.6f}, std: {np.std(val_mse):.6f}")
    print(f"  Saved -> {threshold_path}")

    # ── 10. Plot error distributions ─────────────────────────────────────

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(train_mse, bins=50, alpha=0.7, color="steelblue", edgecolor="black")
    axes[0].axvline(threshold, color="red", linestyle="--", linewidth=2,
                    label=f"Threshold (p{THRESHOLD_PERCENTILE}) = {threshold:.4f}")
    axes[0].set_xlabel("Reconstruction MSE")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Training Set — Reconstruction Error")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(val_mse, bins=50, alpha=0.7, color="darkorange", edgecolor="black")
    axes[1].axvline(threshold, color="red", linestyle="--", linewidth=2,
                    label=f"Threshold (p{THRESHOLD_PERCENTILE}) = {threshold:.4f}")
    axes[1].set_xlabel("Reconstruction MSE")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Validation Set — Reconstruction Error")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    dist_path = OUTPUT_DIR / "error_distribution.png"
    plt.savefig(dist_path, dpi=150)
    plt.close()
    print(f"  Error distributions -> {dist_path}")

    # ── 11. Final report ─────────────────────────────────────────────────

    best_train = min(history.history["loss"])
    best_val   = min(history.history["val_loss"])
    n_epochs   = len(history.history["loss"])

    # Count val samples exceeding threshold (false alarm rate on normal data)
    val_above = int((val_mse > threshold).sum())

    print("\n" + "=" * 62)
    print("TRAINING COMPLETE")
    print("=" * 62)
    print(f"  Model parameters : {model.count_params():,}")
    print(f"  Best train loss  : {best_train:.6f}")
    print(f"  Best val loss    : {best_val:.6f}")
    print(f"  Epochs trained   : {n_epochs}")
    print(f"  Anomaly threshold: {threshold:.6f} (p{THRESHOLD_PERCENTILE})")
    print(f"  Val false alarms : {val_above}/{len(val_mse)} ({100*val_above/len(val_mse):.1f}%)")
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
