#!/usr/bin/env python3
"""
Cross-check the firmware inference path (TFLite Micro C++ + fall_math.h, built
for the host by host_harness/build.sh) against the Python TFLite INT8 reference.

Run from the repository root after convert_model.py and host_harness/build.sh:
    python deployment/validation/run_host_harness.py

Checks
  1. windows: per-window anomaly score, TFLM C++ vs Python INT8 interpreter, on
     REAL train/val windows and the SYNTHETIC fall windows.
  2. stream : the raw CSVs replayed sample-by-sample through the firmware ring
     buffer / normalisation / hop logic vs the Python firmware-style windows.
Writes deployment/validation/host_harness_results.json
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import validate_tflite as vt  # noqa: E402

HARNESS = HERE / "host_harness" / "build" / "host_harness"
OUT = HERE / "host_harness_results.json"


def run(mode, payload):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(payload)
        path = f.name
    try:
        p = subprocess.run([str(HARNESS), mode, path], capture_output=True, text=True, check=True)
    finally:
        os.unlink(path)
    return p.stdout.split(), p.stderr.strip()


def compare(a, b, thr=vt.PROVISIONAL_THRESHOLD):
    a, b = np.asarray(a), np.asarray(b)
    return {"n": int(len(a)), "max_abs_diff": float(np.abs(a - b).max()),
            "mean_abs_diff": float(np.abs(a - b).mean()),
            "decision_agreement": float(((a > thr) == (b > thr)).mean())}


def main():
    if not HARNESS.exists():
        sys.exit(f"{HARNESS} missing - run deployment/validation/host_harness/build.sh first")
    i8 = vt.TFLiteRunner(vt.CONV / "fall_detection_int8.tflite")
    res = {"provisional_threshold": vt.PROVISIONAL_THRESHOLD, "windows": {}, "stream": {}}

    sets = {"real_train": np.load(ROOT / "data/processed/X_train.npy").astype(np.float32),
            "real_val": np.load(ROOT / "data/processed/X_val.npy").astype(np.float32),
            "synthetic_falls": vt.synthetic_falls()}
    for name, x in sets.items():
        lines, log = run("windows", struct.pack("<i", len(x)) + x.astype("<f4").tobytes())
        c_scores = [float(v) for v in lines]
        py_scores = vt.mse(x, i8.reconstruct(x))
        res["windows"][name] = compare(c_scores, py_scores)
        res["arena"] = log

    zoh_raw, _ = vt.firmware_style_raw_streams()
    payload = struct.pack("<i", len(zoh_raw))
    for r in zoh_raw:
        payload += struct.pack("<i", len(r)) + r.astype("<f4").tobytes()
    lines, _ = run("stream", payload)
    c_scores = [float(l.split(",")[2]) for l in lines]
    py_windows, _ = vt.firmware_style_windows()
    py_scores = vt.mse(py_windows, i8.reconstruct(py_windows))
    if len(c_scores) != len(py_scores):
        sys.exit(f"window count mismatch: C {len(c_scores)} vs Python {len(py_scores)}")
    res["stream"] = compare(c_scores, py_scores)

    OUT.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    worst = max([v["max_abs_diff"] for v in res["windows"].values()] + [res["stream"]["max_abs_diff"]])
    assert worst < 1e-3, f"firmware path deviates from Python reference (max diff {worst})"
    print("\nFirmware inference path matches the Python INT8 reference.")


if __name__ == "__main__":
    main()
