#!/usr/bin/env python3
"""
Compare the original Keras autoencoder with the converted TFLite models and
check that the firmware's preprocessing reproduces the training pipeline.

Run from the repository root (after convert_model.py):
    python deployment/validation/validate_tflite.py

Writes deployment/validation/validation_results.json and prints a summary.

Datasets are kept separate:
  * REAL normal movement : data/processed/X_train.npy, X_val.npy
                           (recorded on a Nano 33 BLE Sense; X_train was also
                           the INT8 calibration set)
  * SYNTHETIC "falls"    : the same Gaussian generator as test_model.py, with a
                           fixed seed. Not real falls -- reported separately.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import tensorflow as tf
import keras

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True  # keep teammates' folders free of __pycache__
sys.path.insert(0, str(ROOT / "preprocessing"))
import preprocess as pp  # teammates' pipeline, imported read-only  # noqa: E402

CONV = ROOT / "deployment" / "conversion"
OUT = ROOT / "deployment" / "validation" / "validation_results.json"

PROVISIONAL_THRESHOLD = 0.7799            # Member 3's experimentally selected value
TRAINING_P99_THRESHOLD = json.loads((ROOT / "model_output" / "threshold.json").read_text())["threshold"]
SEED = 42


# ---------------------------------------------------------------- helpers
def synthetic_falls(n=200, features=7, seed=SEED):
    """Same generator as test_model.py (already in normalised units), seeded."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(np.vstack([
            rng.normal(0, 0.5, (15, features)),
            rng.normal(0, 0.1, (10, features)),
            rng.normal(3, 1, (5, features)),
            rng.normal(0, 0.2, (20, features)),
        ]))
    return np.asarray(out, dtype=np.float32)


class TFLiteRunner:
    """Runs a .tflite model with TFLite's *reference* kernels. The default CPU path
    (XNNPACK delegate) rounds INT8 requantisation differently from TFLite Micro;
    the reference kernels match the firmware path to ~1e-6 (run_host_harness.py)."""

    def __init__(self, path):
        self.interp = tf.lite.Interpreter(
            model_path=str(path),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

    def reconstruct(self, windows):
        res = []
        for w in windows:
            x = w[np.newaxis].astype(np.float32)
            if self.inp["dtype"] == np.int8:
                s, z = self.inp["quantization"]
                # Same arithmetic as quantizeInput() in FallDetection.ino
                x = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8)
            self.interp.set_tensor(self.inp["index"], x)
            self.interp.invoke()
            y = self.interp.get_tensor(self.out["index"])
            if self.out["dtype"] == np.int8:
                s, z = self.out["quantization"]
                y = (y.astype(np.float32) - z) * s
            res.append(y[0])
        return np.asarray(res, dtype=np.float32)


def mse(x, r):
    # Mean over all 50x7 values in normalised space -- identical to test_model.py
    return ((x - r) ** 2).mean(axis=(1, 2))


def confusion(normal_err, fall_err, thr):
    tp = int((fall_err > thr).sum()); fn = int((fall_err <= thr).sum())
    fp = int((normal_err > thr).sum()); tn = int((normal_err <= thr).sum())
    tot = tp + tn + fp + fn
    return {"threshold": round(float(thr), 4), "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "accuracy": round((tp + tn) / tot, 4),
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None}


def compare(name, x, rec_ref, rec_q, err_ref, err_q, thr):
    agree = ((err_ref > thr) == (err_q > thr))
    return {
        "dataset": name, "n_windows": int(len(x)),
        "reconstruction_max_abs_diff": round(float(np.abs(rec_ref - rec_q).max()), 5),
        "reconstruction_mean_abs_diff": round(float(np.abs(rec_ref - rec_q).mean()), 5),
        "mse_mean_ref": round(float(err_ref.mean()), 5),
        "mse_mean_test": round(float(err_q.mean()), 5),
        "mse_mean_abs_diff": round(float(np.abs(err_ref - err_q).mean()), 5),
        "mse_max_abs_diff": round(float(np.abs(err_ref - err_q).max()), 5),
        "mse_mean_rel_diff_pct": round(float((np.abs(err_ref - err_q) / err_ref).mean() * 100), 3),
        "mse_pearson_r": round(float(np.corrcoef(err_ref, err_q)[0, 1]), 6),
        "decision_agreement_at_threshold": round(float(agree.mean()), 4),
        "decision_disagreements": int((~agree).sum()),
    }


# ------------------------------------------------- firmware-pipeline replica
def firmware_style_raw_streams():
    """Per-file raw [ax,ay,az,gx,gy,gz] streams sampled the way the firmware does:
    every 50 ms take the *latest* reading (zero-order hold), instead of the linear
    interpolation preprocess.py uses. Also returns the training-style resampled
    7-feature streams from the same files."""
    zoh, interp = [], []
    for label, files in pp.FILES.items():
        for fname in files:
            df = pp.load_file(ROOT / "data" / fname, label)
            interp.append(pp.add_magnitude(pp.resample_df(df, pp.TARGET_HZ))[pp.ALL_FEATURES]
                          .values.astype(np.float32))
            t = df["time_s"].values
            grid = np.arange(t[0], t[-1], 1.0 / pp.TARGET_HZ)
            idx = np.searchsorted(t, grid, side="right") - 1
            zoh.append(df[pp.RAW_FEATURES].values[idx].astype(np.float32))
    return zoh, interp


def norm_constants():
    norm = json.loads((ROOT / "data" / "processed" / "norm_params.json").read_text())
    mu = np.array([norm["mean"][f] for f in pp.ALL_FEATURES], np.float32)
    sd = np.array([norm["std"][f] for f in pp.ALL_FEATURES], np.float32)
    return mu, sd


def stream_windows(stream7, mu, sd):
    """Windows the firmware would score: first after 50 samples, then every 25."""
    n = (stream7 - mu) / sd
    return [n[s:s + pp.WINDOW_SIZE] for s in range(0, len(n) - pp.WINDOW_SIZE + 1, pp.STEP)]


def firmware_style_windows():
    mu, sd = norm_constants()
    zoh_raw, interp7 = firmware_style_raw_streams()
    zoh, interp = [], []
    for raw in zoh_raw:
        mag = np.sqrt((raw[:, :3] ** 2).sum(1, keepdims=True))
        zoh += stream_windows(np.hstack([raw, mag]), mu, sd)
    for s7 in interp7:
        interp += stream_windows(s7, mu, sd)
    return np.asarray(zoh, np.float32), np.asarray(interp, np.float32)


def check_header_constants():
    """normalization_params.h must equal norm_params.json (float32 precision)."""
    norm = json.loads((ROOT / "data" / "processed" / "norm_params.json").read_text())
    text = (ROOT / "deployment" / "arduino" / "FallDetection" / "normalization_params.h").read_text()

    def arr(name):
        line = next(l for l in text.splitlines() if l.startswith(f"static const float {name}"))
        return np.array([float(v.strip().rstrip("f")) for v in line.split("{")[1].split("}")[0].split(",")])

    mu = np.array([norm["mean"][f] for f in pp.ALL_FEATURES])
    sd = np.array([norm["std"][f] for f in pp.ALL_FEATURES])
    return {"mean_max_abs_diff": float(np.abs(arr("FEATURE_MEAN") - mu).max()),
            "std_max_abs_diff": float(np.abs(arr("FEATURE_STD") - sd).max())}


# ------------------------------------------------------------------- main
def main():
    np.random.seed(SEED)
    keras_model = keras.models.load_model(ROOT / "model_output" / "fall_detection_model.keras")
    f32 = TFLiteRunner(CONV / "fall_detection_float32.tflite")
    i8 = TFLiteRunner(CONV / "fall_detection_int8.tflite")

    data = {
        "real_train": np.load(ROOT / "data" / "processed" / "X_train.npy").astype(np.float32),
        "real_val": np.load(ROOT / "data" / "processed" / "X_val.npy").astype(np.float32),
        "synthetic_falls": synthetic_falls(),
    }
    rec, err = {}, {}
    for k, x in data.items():
        rec[k] = {"keras": keras_model.predict(x, verbose=0, batch_size=64),
                  "tflite_f32": f32.reconstruct(x), "tflite_int8": i8.reconstruct(x)}
        err[k] = {m: mse(x, r) for m, r in rec[k].items()}

    results = {"provisional_threshold": PROVISIONAL_THRESHOLD,
               "training_p99_threshold": TRAINING_P99_THRESHOLD,
               "header_constants_vs_json": check_header_constants(),
               "model_comparison": [], "classification": {}, "recalibration": {}}

    for k in data:
        for m in ("tflite_f32", "tflite_int8"):
            c = compare(f"{k}: keras vs {m}", data[k], rec[k]["keras"], rec[k][m],
                        err[k]["keras"], err[k][m], PROVISIONAL_THRESHOLD)
            results["model_comparison"].append(c)

    # Classification (synthetic falls vs real validation windows), per model.
    for m in ("keras", "tflite_f32", "tflite_int8"):
        results["classification"][m] = {
            "real_val_vs_synthetic_falls@0.7799": confusion(err["real_val"][m], err["synthetic_falls"][m], PROVISIONAL_THRESHOLD),
            "real_val_vs_synthetic_falls@train_p99": confusion(err["real_val"][m], err["synthetic_falls"][m], TRAINING_P99_THRESHOLD),
            "real_train_false_alarm_rate@0.7799": round(float((err["real_train"][m] > PROVISIONAL_THRESHOLD).mean()), 4),
        }

    # Recalibration: threshold for the INT8 model that keeps the same false-alarm
    # rank on REAL training data as 0.7799 has for the Keras model (quantile mapping).
    q = float((err["real_train"]["keras"] <= PROVISIONAL_THRESHOLD).mean())
    thr_i8 = float(np.quantile(err["real_train"]["tflite_int8"], q))
    results["recalibration"] = {
        "method": "quantile mapping on REAL training-window MSE: find the INT8 threshold at the same "
                  "percentile that 0.7799 occupies in the Keras training-MSE distribution",
        "keras_percentile_of_0.7799": round(q * 100, 2),
        "int8_equivalent_threshold": round(thr_i8, 4),
        "int8_at_equivalent_threshold": confusion(err["real_val"]["tflite_int8"], err["synthetic_falls"]["tflite_int8"], thr_i8),
    }

    # Firmware sampling vs training resampling (sensitivity, REAL data).
    zoh, interp = firmware_style_windows()
    e_zoh = mse(zoh, i8.reconstruct(zoh))
    e_int = mse(interp, i8.reconstruct(interp))
    results["sampling_sensitivity_int8"] = {
        "note": "Same raw CSVs, windowed per file (step 25). 'interp' = training-style linear "
                "interpolation; 'zoh' = firmware-style latest-sample-every-50ms.",
        "n_windows": int(len(zoh)),
        "mse_mean_interp": round(float(e_int.mean()), 4), "mse_mean_zoh": round(float(e_zoh.mean()), 4),
        "mse_median_interp": round(float(np.median(e_int)), 4), "mse_median_zoh": round(float(np.median(e_zoh)), 4),
        "false_alarm_rate_interp@0.7799": round(float((e_int > PROVISIONAL_THRESHOLD).mean()), 4),
        "false_alarm_rate_zoh@0.7799": round(float((e_zoh > PROVISIONAL_THRESHOLD).mean()), 4),
    }

    # Gyro-bias sensitivity: what a board with a different zero-rate offset would see.
    bias_hdr = json.loads((CONV / "conversion_report.json").read_text())["training_gyro_rest_bias_dps"]["value"]
    norm = json.loads((ROOT / "data" / "processed" / "norm_params.json").read_text())
    gstd = np.array([norm["std"][f] for f in ("Gyro_X", "Gyro_Y", "Gyro_Z")], np.float32)
    shifted = data["real_val"].copy()
    shifted[..., 3:6] -= np.array(bias_hdr, np.float32) / gstd     # board with ~0 dps offset
    e_shift = mse(shifted, i8.reconstruct(shifted))
    results["gyro_bias_sensitivity_int8"] = {
        "note": "REAL val windows with the training board's gyro offset removed, i.e. what an "
                "unbiased board would feed the model without GYRO_BIAS_MATCH.",
        "training_gyro_rest_bias_dps": bias_hdr,
        "mse_mean_original": round(float(err["real_val"]["tflite_int8"].mean()), 4),
        "mse_mean_bias_removed": round(float(e_shift.mean()), 4),
        "false_alarm_rate_original@0.7799": round(float((err["real_val"]["tflite_int8"] > PROVISIONAL_THRESHOLD).mean()), 4),
        "false_alarm_rate_bias_removed@0.7799": round(float((e_shift > PROVISIONAL_THRESHOLD).mean()), 4),
    }

    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    # Hard checks that should fail CI-style if conversion regresses.
    hc = results["header_constants_vs_json"]
    assert hc["mean_max_abs_diff"] < 1e-5 and hc["std_max_abs_diff"] < 1e-5, "header constants drifted"
    f32_val = next(c for c in results["model_comparison"] if c["dataset"] == "real_val: keras vs tflite_f32")
    assert f32_val["mse_max_abs_diff"] < 1e-4, "float32 TFLite does not match Keras"
    i8_val = next(c for c in results["model_comparison"] if c["dataset"] == "real_val: keras vs tflite_int8")
    assert i8_val["mse_pearson_r"] > 0.95, "INT8 anomaly scores poorly correlated with Keras"
    print("\nAll validation assertions passed.")


if __name__ == "__main__":
    main()
