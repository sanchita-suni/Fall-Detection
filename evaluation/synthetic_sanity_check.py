#!/usr/bin/env python3
"""
Synthetic sanity check for the fall detection autoencoder.

WHAT THIS IS: a check that the scoring pipeline runs end to end and that the
model's reconstruction error rises on windows that look nothing like the
training data. WHAT THIS IS NOT: evidence that real falls are detected.

The "fall" windows are entirely synthetic Gaussian noise in normalised
(z-score) units, built from four blocks: 15 samples of N(0, 0.5), 10 of
N(0, 0.1) ("free fall"), 5 of N(3, 1) on every feature at once ("impact",
a 3-sigma spike), and 20 of N(0, 0.2) ("still"). A real fall does not look
like this: it does not move all seven features by 3 standard deviations at
the same time, and the surrounding samples are not white noise. Treat the
recall numbers below as a pipeline test only. For real falls see
evaluation/sisfall/.

Normal windows are the real validation windows (data/processed/X_val.npy).
Those windows overlap training windows (random split of 50 % overlapping
windows), so the false-alarm rate here is optimistic; see
evaluation/grouped_split.py for the leakage-free number.

The generator is seeded (numpy default_rng(42)), identical to the one in
deployment/validation/validate_tflite.py, so the Keras results here match
that file's.

Outputs:
  evaluation/results/synthetic_sanity_check.json
  evaluation/figures/synthetic_sanity_check.png

Usage (from any directory):
  python evaluation/synthetic_sanity_check.py
"""

import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow.keras.models import load_model  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
X_VAL_PATH = ROOT / "data" / "processed" / "X_val.npy"
MODEL_PATH = ROOT / "model_output" / "fall_detection_model.keras"
RESULTS_PATH = ROOT / "evaluation" / "results" / "synthetic_sanity_check.json"
FIGURE_PATH = ROOT / "evaluation" / "figures" / "synthetic_sanity_check.png"

SEED = 42
N_FALLS = 200
FIRMWARE_THRESHOLD = 0.7799  # what deployment/arduino/FallDetection ships


def generate_fall_window(rng, features, window_size=50):
    normal = rng.normal(0, 0.5, (15, features))
    free_fall = rng.normal(0, 0.1, (10, features))
    impact = rng.normal(3, 1, (5, features))
    still = rng.normal(0, 0.2, (20, features))
    window = np.vstack([normal, free_fall, impact, still])
    assert window.shape[0] == window_size
    return window


def reconstruction_errors(model, X):
    """Per-window MSE over all timesteps and features (normalised units)."""
    recon = model.predict(X, verbose=0)
    return np.mean((X - recon) ** 2, axis=(1, 2))


def confusion(normal_errors, fall_errors, threshold):
    tp = int((fall_errors > threshold).sum())
    fn = int((fall_errors <= threshold).sum())
    fp = int((normal_errors > threshold).sum())
    tn = int((normal_errors <= threshold).sum())
    return {
        "threshold": round(float(threshold), 4),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy": round((tp + tn) / (tp + tn + fp + fn), 4),
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "synthetic_recall": round(tp / (tp + fn), 4),
        "false_alarm_rate_real_val": round(fp / (fp + tn), 4),
    }


def main():
    X_val = np.load(X_VAL_PATH)
    model = load_model(MODEL_PATH)
    print("Validation windows:", X_val.shape)

    rng = np.random.default_rng(SEED)
    fall_data = np.array(
        [generate_fall_window(rng, X_val.shape[2]) for _ in range(N_FALLS)],
        dtype=np.float32,
    )

    normal_errors = reconstruction_errors(model, X_val)
    fall_errors = reconstruction_errors(model, fall_data)

    p99 = json.loads((ROOT / "model_output" / "threshold.json").read_text())["threshold"]
    results = {
        "description": (
            "Synthetic sanity check. Normal = real validation windows (overlap "
            "training windows). Falls = synthetic noise windows with a 5-sample "
            "+3 sigma block on every feature. Pipeline check only; not evidence "
            "that real falls are detected."
        ),
        "seed": SEED,
        "n_normal_windows": int(len(normal_errors)),
        "n_synthetic_fall_windows": int(len(fall_errors)),
        "normal_mse_median": round(float(np.median(normal_errors)), 4),
        "synthetic_fall_mse_median": round(float(np.median(fall_errors)), 4),
        "at_firmware_threshold_0.7799": confusion(normal_errors, fall_errors, FIRMWARE_THRESHOLD),
        "at_training_p99": confusion(normal_errors, fall_errors, p99),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    bins = np.linspace(0, max(normal_errors.max(), fall_errors.max()), 60)
    plt.figure(figsize=(8, 4.5))
    plt.hist(normal_errors, bins=bins, alpha=0.6, label="Real validation windows (normal)")
    plt.hist(fall_errors, bins=bins, alpha=0.6, label="Synthetic noise windows (not real falls)")
    plt.axvline(FIRMWARE_THRESHOLD, color="k", linestyle="--", linewidth=1,
                label=f"Firmware threshold {FIRMWARE_THRESHOLD}")
    plt.xlabel("Reconstruction MSE")
    plt.ylabel("Windows")
    plt.title("Synthetic sanity check (pipeline test, not real falls)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_PATH, dpi=150)
    plt.close()

    c = results["at_firmware_threshold_0.7799"]
    print("\n--- Synthetic sanity check @ 0.7799 ---")
    print("TP:", c["TP"], "FP:", c["FP"], "TN:", c["TN"], "FN:", c["FN"])
    print("Precision:", c["precision"], " Synthetic recall:", c["synthetic_recall"])
    print(f"Wrote {RESULTS_PATH.relative_to(ROOT)} and {FIGURE_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
