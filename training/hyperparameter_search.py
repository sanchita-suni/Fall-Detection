#!/usr/bin/env python3
"""
Fall Detection - Hyperparameter Experiments
============================================
Systematically tests different autoencoder configurations and logs
results for comparison. Experiments vary filter counts, kernel sizes,
bottleneck dimension, learning rate, and batch size.

All experiments use the same preprocessed data (window_size=50,
7 features). To test different window sizes, re-run
preprocessing/preprocess.py with a different WINDOW_SIZE first.

Outputs written to model_output/experiments/:
  experiment_log.csv     - machine-readable results
  experiment_report.txt  - human-readable summary
  best_model.keras       - model with lowest validation loss

Usage:
  python training/hyperparameter_search.py
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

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
OUTPUT_DIR = ROOT / "model_output" / "experiments"

WINDOW_SIZE = 50
N_FEATURES  = 7
RANDOM_SEED = 42

# Max epochs per experiment (early stopping will likely trigger sooner)
MAX_EPOCHS = 50
PATIENCE   = 10
THRESHOLD_PERCENTILE = 99

# ── Experiment Definitions ────────────────────────────────────────────────────
# Each experiment varies one or two hyperparameters from the baseline.

EXPERIMENTS = [
    # ── Baseline (matches README architecture) ──
    {
        "name": "baseline",
        "filters": (16, 8, 4),
        "kernels": (7, 5, 3),
        "lr": 1e-3,
        "batch_size": 32,
    },
    # ── Filter count variations ──
    {
        "name": "wider_32-16-8",
        "filters": (32, 16, 8),
        "kernels": (7, 5, 3),
        "lr": 1e-3,
        "batch_size": 32,
    },
    {
        "name": "narrow_8-4-2",
        "filters": (8, 4, 2),
        "kernels": (7, 5, 3),
        "lr": 1e-3,
        "batch_size": 32,
    },
    # ── Kernel size variations ──
    {
        "name": "small_kernels_5-3-3",
        "filters": (16, 8, 4),
        "kernels": (5, 3, 3),
        "lr": 1e-3,
        "batch_size": 32,
    },
    {
        "name": "large_kernels_9-7-5",
        "filters": (16, 8, 4),
        "kernels": (9, 7, 5),
        "lr": 1e-3,
        "batch_size": 32,
    },
    # ── Learning rate variations ──
    {
        "name": "lr_5e-4",
        "filters": (16, 8, 4),
        "kernels": (7, 5, 3),
        "lr": 5e-4,
        "batch_size": 32,
    },
    {
        "name": "lr_1e-4",
        "filters": (16, 8, 4),
        "kernels": (7, 5, 3),
        "lr": 1e-4,
        "batch_size": 32,
    },
    # ── Batch size variations ──
    {
        "name": "batch_16",
        "filters": (16, 8, 4),
        "kernels": (7, 5, 3),
        "lr": 1e-3,
        "batch_size": 16,
    },
    {
        "name": "batch_64",
        "filters": (16, 8, 4),
        "kernels": (7, 5, 3),
        "lr": 1e-3,
        "batch_size": 64,
    },
    # ── Combined: wider filters + larger kernels ──
    {
        "name": "wider_large_k",
        "filters": (32, 16, 8),
        "kernels": (9, 7, 5),
        "lr": 1e-3,
        "batch_size": 32,
    },
    # ── Combined: minimal model (smallest for Arduino) ──
    {
        "name": "minimal_8-4-2_k5-3-3",
        "filters": (8, 4, 2),
        "kernels": (5, 3, 3),
        "lr": 1e-3,
        "batch_size": 32,
    },
    # ── Combined: wider filters + slower LR ──
    {
        "name": "wider_slow_lr",
        "filters": (32, 16, 8),
        "kernels": (7, 5, 3),
        "lr": 5e-4,
        "batch_size": 32,
    },
]


# ── Model Builder ─────────────────────────────────────────────────────────────

def build_autoencoder(window_size, n_features, filters, kernels):
    """Build autoencoder with given hyperparameters (same arch as train script)."""
    inputs = layers.Input(shape=(window_size, n_features))

    # Encoder
    x = layers.Conv1D(filters[0], kernels[0], padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(filters[1], kernels[1], padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(filters[2], kernels[2], padding="same", activation="relu")(x)

    # Decoder
    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1D(filters[1], kernels[1], padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    x = layers.UpSampling1D(2)(x)
    x = layers.Conv1D(filters[0], kernels[0], padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    # Adaptive padding/cropping
    decoded_len = (window_size // 2 // 2) * 4
    diff = window_size - decoded_len
    if diff > 0:
        x = layers.ZeroPadding1D((diff // 2, diff - diff // 2))(x)
    elif diff < 0:
        crop = -diff
        x = layers.Cropping1D((crop // 2, crop - crop // 2))(x)

    outputs = layers.Conv1D(n_features, 1, padding="same")(x)

    return keras.Model(inputs, outputs)


# ── Run One Experiment ────────────────────────────────────────────────────────

def run_experiment(exp, X_train, X_val):
    """Train one configuration. Returns dict of results."""
    name = exp["name"]
    print(f"\n{'─'*62}")
    print(f"  Experiment: {name}")
    print(f"  filters={exp['filters']}  kernels={exp['kernels']}  "
          f"lr={exp['lr']}  batch={exp['batch_size']}")
    print(f"{'─'*62}")

    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Build & compile
    model = build_autoencoder(WINDOW_SIZE, N_FEATURES, exp["filters"], exp["kernels"])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=exp["lr"]), loss="mse")

    n_params = model.count_params()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True, verbose=0
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=0
        ),
    ]

    t0 = time.time()
    history = model.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=MAX_EPOCHS,
        batch_size=exp["batch_size"],
        callbacks=callbacks,
        verbose=0,
    )
    train_time = time.time() - t0

    best_train_loss = min(history.history["loss"])
    best_val_loss   = min(history.history["val_loss"])
    n_epochs        = len(history.history["loss"])

    # Compute threshold on training data
    train_pred = model.predict(X_train, verbose=0)
    train_mse  = np.mean((X_train - train_pred) ** 2, axis=(1, 2))
    threshold  = float(np.percentile(train_mse, THRESHOLD_PERCENTILE))

    # Val error stats
    val_pred = model.predict(X_val, verbose=0)
    val_mse  = np.mean((X_val - val_pred) ** 2, axis=(1, 2))
    val_above = int((val_mse > threshold).sum())

    print(f"  params={n_params:,}  epochs={n_epochs}  "
          f"train_loss={best_train_loss:.6f}  val_loss={best_val_loss:.6f}  "
          f"threshold={threshold:.6f}  time={train_time:.1f}s")

    return {
        "name":           name,
        "filters":        str(exp["filters"]),
        "kernels":        str(exp["kernels"]),
        "lr":             exp["lr"],
        "batch_size":     exp["batch_size"],
        "n_params":       n_params,
        "epochs":         n_epochs,
        "best_train_loss": best_train_loss,
        "best_val_loss":  best_val_loss,
        "threshold_p99":  threshold,
        "train_mse_mean": float(np.mean(train_mse)),
        "val_mse_mean":   float(np.mean(val_mse)),
        "val_false_alarms": val_above,
        "train_time_s":   round(train_time, 1),
        "model":          model,
        "history":        history.history,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading preprocessed data...")
    X_train = np.load(DATA_DIR / "X_train.npy")
    X_val   = np.load(DATA_DIR / "X_val.npy")
    print(f"  X_train: {X_train.shape}    X_val: {X_val.shape}")

    # Run all experiments
    results = []
    for exp in EXPERIMENTS:
        result = run_experiment(exp, X_train, X_val)
        results.append(result)

    # ── Find best model ──────────────────────────────────────────────────
    best = min(results, key=lambda r: r["best_val_loss"])
    print(f"\n{'='*62}")
    print(f"BEST MODEL: {best['name']}")
    print(f"  Val loss: {best['best_val_loss']:.6f}")
    print(f"  Params:   {best['n_params']:,}")
    print(f"{'='*62}")

    # Save best model
    best["model"].save(OUTPUT_DIR / "best_model.keras")

    # ── Save CSV log ─────────────────────────────────────────────────────
    csv_fields = [
        "name", "filters", "kernels", "lr", "batch_size", "n_params",
        "epochs", "best_train_loss", "best_val_loss", "threshold_p99",
        "train_mse_mean", "val_mse_mean", "val_false_alarms", "train_time_s",
    ]
    csv_path = OUTPUT_DIR / "experiment_log.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"\nExperiment log -> {csv_path}")

    # ── Save human-readable report ───────────────────────────────────────
    report_path = OUTPUT_DIR / "experiment_report.txt"
    with open(report_path, "w") as f:
        f.write("Fall Detection — Hyperparameter Experiment Report\n")
        f.write("=" * 62 + "\n\n")
        f.write(f"Dataset: X_train {X_train.shape}, X_val {X_val.shape}\n")
        f.write(f"Window size: {WINDOW_SIZE}, Features: {N_FEATURES}\n")
        f.write(f"Max epochs: {MAX_EPOCHS}, Early stopping patience: {PATIENCE}\n")
        f.write(f"Threshold percentile: {THRESHOLD_PERCENTILE}\n\n")

        # Sorted by val loss
        sorted_results = sorted(results, key=lambda r: r["best_val_loss"])

        f.write(f"{'Rank':<5} {'Name':<25} {'Params':>8} {'Epochs':>7} "
                f"{'Train Loss':>11} {'Val Loss':>11} {'Threshold':>11} "
                f"{'Val FA':>7} {'Time(s)':>8}\n")
        f.write("-" * 105 + "\n")

        for i, r in enumerate(sorted_results, 1):
            marker = " <-- BEST" if r["name"] == best["name"] else ""
            f.write(
                f"{i:<5} {r['name']:<25} {r['n_params']:>8,} {r['epochs']:>7} "
                f"{r['best_train_loss']:>11.6f} {r['best_val_loss']:>11.6f} "
                f"{r['threshold_p99']:>11.6f} {r['val_false_alarms']:>7} "
                f"{r['train_time_s']:>8.1f}{marker}\n"
            )

        f.write("\n\nDetailed Configuration per Experiment:\n")
        f.write("-" * 62 + "\n")
        for r in sorted_results:
            f.write(f"\n  {r['name']}:\n")
            f.write(f"    filters={r['filters']}  kernels={r['kernels']}\n")
            f.write(f"    lr={r['lr']}  batch_size={r['batch_size']}\n")
            f.write(f"    params={r['n_params']:,}  epochs={r['epochs']}\n")
            f.write(f"    train_loss={r['best_train_loss']:.6f}  "
                    f"val_loss={r['best_val_loss']:.6f}\n")
            f.write(f"    threshold(p{THRESHOLD_PERCENTILE})={r['threshold_p99']:.6f}\n")

        f.write(f"\n\nNOTE: Window size experiments require re-running\n")
        f.write(f"preprocessing/preprocess.py with a different WINDOW_SIZE,\n")
        f.write(f"then re-running this script. Current window size: {WINDOW_SIZE}\n")

    print(f"Experiment report -> {report_path}")

    # ── Plot comparison ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    names     = [r["name"] for r in sorted_results]
    val_losses = [r["best_val_loss"] for r in sorted_results]
    params    = [r["n_params"] for r in sorted_results]
    thresholds = [r["threshold_p99"] for r in sorted_results]

    # Val loss comparison
    colors = ["forestgreen" if r["name"] == best["name"] else "steelblue"
              for r in sorted_results]
    axes[0].barh(names, val_losses, color=colors, edgecolor="black", alpha=0.8)
    axes[0].set_xlabel("Validation Loss (MSE)")
    axes[0].set_title("Val Loss by Experiment (lower = better)")
    axes[0].invert_yaxis()
    axes[0].grid(True, alpha=0.3, axis="x")

    # Params vs val loss scatter
    for r in results:
        c = "red" if r["name"] == best["name"] else "steelblue"
        axes[1].scatter(r["n_params"], r["best_val_loss"], s=80, c=c,
                        edgecolors="black", zorder=3)
        axes[1].annotate(r["name"], (r["n_params"], r["best_val_loss"]),
                         fontsize=7, ha="left", va="bottom")
    axes[1].set_xlabel("Parameter Count")
    axes[1].set_ylabel("Validation Loss")
    axes[1].set_title("Model Size vs Performance")
    axes[1].grid(True, alpha=0.3)

    # Threshold comparison
    axes[2].barh(names, thresholds, color=colors, edgecolor="black", alpha=0.8)
    axes[2].set_xlabel(f"Threshold (p{THRESHOLD_PERCENTILE})")
    axes[2].set_title("Anomaly Threshold by Experiment")
    axes[2].invert_yaxis()
    axes[2].grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    plot_path = OUTPUT_DIR / "experiment_comparison.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Comparison plot -> {plot_path}")

    # ── Training curves for all experiments ──────────────────────────────
    n_exp = len(results)
    n_cols = 4
    n_rows = (n_exp + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows))
    axes = axes.flatten() if n_exp > 1 else [axes]

    for i, r in enumerate(results):
        ax = axes[i]
        ax.plot(r["history"]["loss"], label="Train", linewidth=1.5)
        ax.plot(r["history"]["val_loss"], label="Val", linewidth=1.5)
        ax.set_title(r["name"], fontsize=9)
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_ylabel("MSE", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

    # Hide unused subplots
    for j in range(n_exp, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Training Curves — All Experiments", fontsize=13, y=1.01)
    plt.tight_layout()
    curves_path = OUTPUT_DIR / "all_training_curves.png"
    plt.savefig(curves_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"All training curves -> {curves_path}")

    print(f"\nDone. Best model: {best['name']} (val_loss={best['best_val_loss']:.6f})")


if __name__ == "__main__":
    main()
