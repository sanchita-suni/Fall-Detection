#!/usr/bin/env python3
"""
Leakage-free evaluation of the baseline autoencoder: leave one recording out.

Why: preprocessing/preprocess.py cuts 50 % overlapping windows from all five
recordings and splits the windows at random. Every validation window then
shares half its samples with a training window (often two), so validation
MSE and the false-alarm rate measure memory as much as generalisation.

What this script does, per fold (one fold per CSV in data/):
  - Hold out one whole recording as the test set. Every fold keeps at least
    one sitting and one walking recording in training (checked).
  - Window each recording separately (no window straddles two files).
  - For early stopping and LR reduction, the training recordings are split
    in time: first 80 % of each recording -> fit windows, last 20 % ->
    monitor windows. The held-out recording is never used to pick epochs.
  - Z-score with mean/std of the fit windows only.
  - Train the deployed architecture (16-8-4, kernels 7-5-3) with the same
    hyperparameters as training/train_autoencoder.py: Adam 1e-3, MSE,
    50 epochs, batch 32, EarlyStopping(patience 10, restore best),
    ReduceLROnPlateau(0.5, patience 5).
  - Threshold (a): the 99th percentile of this fold's fit-window MSE.
    Threshold (b): 0.7799, the firmware threshold. 0.7799 was chosen in the
    deployed model's normalised units; each fold has its own normalisation,
    so (b) is a like-for-like rule, not the exact firmware operating point.
  - Report held-out MSE and the false-alarm rate on the held-out (normal)
    windows at both thresholds.

For comparison it also reports:
  - random_split_reference: the deployed model on the original random split
    (data/processed/X_val.npy), which is what the README used to quote.
  - time_split_reference: the same training code with every recording split
    in time (60/20/20), so no test window overlaps a training window but the
    sessions and board placements are shared. This separates overlap leakage
    from the effect of a new recording.

Output: evaluation/results/grouped_split.json
Usage (from any directory): python evaluation/grouped_split.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

from preprocessing.preprocess import (  # noqa: E402
    ALL_FEATURES, DATA_DIR, FILES, LABEL_NAMES, STEP, WINDOW_SIZE,
    load_recording, make_windows,
)
from training import train_autoencoder as ta  # noqa: E402

RESULTS_PATH = ROOT / "evaluation" / "results" / "grouped_split.json"
SEED = 42
FIRMWARE_THRESHOLD = 0.7799
MONITOR_FRACTION = 0.2


def window(arr, label):
    labels = np.full(len(arr), label, dtype=int)
    X, _ = make_windows(arr, labels, WINDOW_SIZE, STEP)
    return X.reshape(-1, WINDOW_SIZE, len(ALL_FEATURES))


def load_all():
    recs = []
    for label, names in FILES.items():
        for name in names:
            _, df = load_recording(DATA_DIR / name, label)
            recs.append({"file": name, "label": label, "data": df[ALL_FEATURES].values.astype(np.float32)})
    return recs


def mse(model, X):
    return np.mean((X - model.predict(X, verbose=0)) ** 2, axis=(1, 2))


def train_and_score(fit, mon, test):
    """Normalise on fit windows, train the baseline, score the test windows."""
    X_fit, X_mon, X_test = np.concatenate(fit), np.concatenate(mon), np.concatenate(test)
    flat = X_fit.reshape(-1, X_fit.shape[-1])
    mean, std = flat.mean(axis=0), flat.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    norm = lambda X: ((X - mean) / std).astype(np.float32)
    X_fit, X_mon, X_test = norm(X_fit), norm(X_mon), norm(X_test)

    keras.utils.set_random_seed(SEED)
    model = ta.build_autoencoder()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=ta.LEARNING_RATE), loss="mse")
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ]
    hist = model.fit(X_fit, X_fit, validation_data=(X_mon, X_mon), epochs=ta.EPOCHS,
                     batch_size=ta.BATCH_SIZE, callbacks=callbacks, verbose=0, shuffle=True)

    fit_mse, test_mse = mse(model, X_fit), mse(model, X_test)
    p99 = float(np.percentile(fit_mse, ta.THRESHOLD_PERCENTILE))
    return {
        "n_fit_windows": int(len(X_fit)),
        "n_monitor_windows": int(len(X_mon)),
        "n_held_out_windows": int(len(X_test)),
        "epochs_trained": len(hist.history["loss"]),
        "fit_mse_mean": round(float(fit_mse.mean()), 4),
        "held_out_mse_mean": round(float(test_mse.mean()), 4),
        "own_p99_threshold": round(p99, 4),
        "false_alarm_rate_at_own_p99": round(float((test_mse > p99).mean()), 4),
        "false_alarm_rate_at_0.7799": round(float((test_mse > FIRMWARE_THRESHOLD).mean()), 4),
        "n_false_alarms_at_own_p99": int((test_mse > p99).sum()),
        "n_false_alarms_at_0.7799": int((test_mse > FIRMWARE_THRESHOLD).sum()),
    }


def run_fold(recs, held_out):
    train_recs = [r for r in recs if r is not held_out]
    labels_in_train = {r["label"] for r in train_recs}
    assert labels_in_train == set(FILES), f"fold {held_out['file']} lacks a class in training"
    fit, mon = [], []
    for r in train_recs:
        cut = int(len(r["data"]) * (1 - MONITOR_FRACTION))
        fit.append(window(r["data"][:cut], r["label"]))
        mon.append(window(r["data"][cut:], r["label"]))
    res = train_and_score(fit, mon, [window(held_out["data"], held_out["label"])])
    return {"held_out": held_out["file"], "held_out_activity": LABEL_NAMES[held_out["label"]], **res}


def time_split_reference(recs):
    """
    Diagnostic: every recording contributes to training and test, split in
    time (first 60 % fit, next 20 % monitor, last 20 % test), windowed per
    segment so no test window shares a sample with a training window. This
    removes overlap leakage but keeps the same sessions and board placements,
    separating 'leakage' from 'new recording'.
    """
    fit, mon, test = [], [], []
    for r in recs:
        n = len(r["data"])
        a, b = int(0.6 * n), int(0.8 * n)
        fit.append(window(r["data"][:a], r["label"]))
        mon.append(window(r["data"][a:b], r["label"]))
        test.append(window(r["data"][b:], r["label"]))
    res = train_and_score(fit, mon, test)
    return {"description": "All 5 recordings, split in time 60/20/20 (fit/monitor/test), no overlapping windows.", **res}


def random_split_reference():
    """The deployed model on the original random window split."""
    proc = ROOT / "data" / "processed"
    model = keras.models.load_model(ROOT / "model_output" / "fall_detection_model.keras")
    X_tr, X_val = np.load(proc / "X_train.npy"), np.load(proc / "X_val.npy")
    tr, va = mse(model, X_tr), mse(model, X_val)
    p99 = float(np.percentile(tr, 99))
    return {
        "description": "Deployed model, original stratified random split of overlapping windows (leaky).",
        "n_train_windows": int(len(X_tr)),
        "n_val_windows": int(len(X_val)),
        "val_mse_mean": round(float(va.mean()), 4),
        "train_p99_threshold": round(p99, 4),
        "false_alarm_rate_at_train_p99": round(float((va > p99).mean()), 4),
        "false_alarm_rate_at_0.7799": round(float((va > FIRMWARE_THRESHOLD).mean()), 4),
    }


def main():
    tf.config.experimental.enable_op_determinism()
    recs = load_all()
    folds = []
    for r in recs:
        f = run_fold(recs, r)
        print(f"{f['held_out']:<14} {f['held_out_activity']:<8} n={f['n_held_out_windows']:4d} "
              f"mse={f['held_out_mse_mean']:.3f} p99={f['own_p99_threshold']:.3f} "
              f"FA@p99={f['false_alarm_rate_at_own_p99']:.3f} FA@0.7799={f['false_alarm_rate_at_0.7799']:.3f} "
              f"epochs={f['epochs_trained']}")
        folds.append(f)

    n = np.array([f["n_held_out_windows"] for f in folds])
    pooled = lambda k: round(float(sum(f[k] for f in folds) / n.sum()), 4)
    keys = ["held_out_mse_mean", "false_alarm_rate_at_own_p99", "false_alarm_rate_at_0.7799"]
    summary = {k: {"mean": round(float(np.mean([f[k] for f in folds])), 4),
                   "std": round(float(np.std([f[k] for f in folds])), 4)} for k in keys}
    summary["pooled_false_alarm_rate_at_own_p99"] = pooled("n_false_alarms_at_own_p99")
    summary["pooled_false_alarm_rate_at_0.7799"] = pooled("n_false_alarms_at_0.7799")

    out = {
        "description": "Leave-one-recording-out evaluation of the 16-8-4 baseline. "
                       "Mean/std are over the 5 folds (unweighted); pooled = all held-out windows together.",
        "seed": SEED,
        "architecture": {"filters": list(ta.FILTERS), "kernels": list(ta.KERNELS)},
        "hyperparameters": {"lr": ta.LEARNING_RATE, "epochs": ta.EPOCHS, "batch_size": ta.BATCH_SIZE,
                            "early_stopping_patience": 10, "monitor": "last 20% of each training recording"},
        "folds": folds,
        "summary": summary,
        "random_split_reference": random_split_reference(),
        "time_split_reference": time_split_reference(recs),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["summary"], indent=2))
    print(json.dumps(out["random_split_reference"], indent=2))
    print(json.dumps(out["time_split_reference"], indent=2))


if __name__ == "__main__":
    main()
