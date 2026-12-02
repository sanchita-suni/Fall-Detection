#!/usr/bin/env python3
"""
Fall Detection — Data Engineering & Preprocessing Pipeline
===========================================================
Loads raw IMU CSVs, resamples to a fixed 20 Hz, adds an acceleration-
magnitude feature, applies z-score normalisation (computed on the
training split only), segments into 50-sample sliding windows with 50 %
overlap, and saves everything needed for model training and Arduino
deployment.

Outputs written to  data/processed/
  norm_params.json   — mean & std per feature (for Python + Arduino)
  X_windows.npy      — all normalised windows  (N, 50, 7)
  y_labels.npy       — corresponding labels     (N,)
  X_train.npy        — training windows         (N_train, 50, 7)
  X_val.npy          — validation windows       (N_val,   50, 7)
  y_train.npy        — training labels          (N_train,)
  y_val.npy          — validation labels        (N_val,)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ── Configuration ──────────────────────────────────────────────────────────────

ROOT       = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "processed"

# label → list of CSV filenames
FILES = {
    0: ["sitting1.csv", "sitting2.csv"],
    1: ["walking1.csv", "walking2.csv", "walking3.csv"],
}
LABEL_NAMES = {0: "sitting", 1: "walking"}

TARGET_HZ   = 20    # Hz to resample every file to
WINDOW_SIZE = 50    # samples per window  (2.5 s at 20 Hz)
OVERLAP     = 0.5   # fraction of window overlap
STEP        = int(WINDOW_SIZE * (1 - OVERLAP))   # 25 samples

RAW_FEATURES = ["Accel_X", "Accel_Y", "Accel_Z", "Gyro_X", "Gyro_Y", "Gyro_Z"]
ALL_FEATURES = RAW_FEATURES + ["Accel_Mag"]

VAL_FRACTION = 0.20
RANDOM_SEED  = 42


# ── Helpers ────────────────────────────────────────────────────────────────────

def parse_time_s(ts: str) -> float:
    """Convert 'HH:MM:SS.mmm' timestamp string to seconds (float)."""
    h, m, rest = ts.split(":")
    sec_str, ms_str = rest.split(".")
    return int(h) * 3600 + int(m) * 60 + int(sec_str) + int(ms_str) / 1000.0


def load_file(path: Path, label: int) -> pd.DataFrame:
    """
    Load one CSV, parse timestamps, drop glitch rows (non-monotonic
    timestamps or duplicate timestamps that would confuse interpolation).
    """
    df = pd.read_csv(path)

    missing = [c for c in ["Timestamp"] + RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    df["time_s"] = df["Timestamp"].map(parse_time_s)

    # Drop rows where time did not increase (sensor glitches / resets)
    n_before = len(df)
    df = df[df["time_s"].diff().fillna(1.0) > 0].reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"    [{path.name}] dropped {n_dropped} non-monotonic row(s)")

    df["label"] = label
    return df


def resample_df(df: pd.DataFrame, target_hz: int) -> pd.DataFrame:
    """
    Resample one activity recording to a uniform *target_hz* grid using
    linear interpolation.  Label is kept as a constant (majority-fill).
    """
    t0, t1 = df["time_s"].iloc[0], df["time_s"].iloc[-1]
    dt     = 1.0 / target_hz
    new_times = np.arange(t0, t1, dt)

    # Index the original data by time, union with the new grid, interpolate
    df_idx = df[RAW_FEATURES + ["label"]].set_index(df["time_s"])

    # Avoid duplicate index entries from floating-point collisions
    df_idx = df_idx[~df_idx.index.duplicated(keep="first")]

    combined_index = df_idx.index.union(pd.Index(new_times))
    df_idx = df_idx.reindex(combined_index)

    df_idx[RAW_FEATURES] = df_idx[RAW_FEATURES].interpolate(method="index")
    df_idx["label"]      = df_idx["label"].ffill().bfill()

    df_out = df_idx.reindex(pd.Index(new_times)).reset_index(names=["time_s"])
    return df_out


def add_magnitude(df: pd.DataFrame) -> pd.DataFrame:
    """Append Accel_Mag = ||a|| = sqrt(Ax^2 + Ay^2 + Az^2)."""
    df = df.copy()
    df["Accel_Mag"] = np.sqrt(
        df["Accel_X"] ** 2 + df["Accel_Y"] ** 2 + df["Accel_Z"] ** 2
    )
    return df


def make_windows(
    data: np.ndarray, labels: np.ndarray, window_size: int, step: int
):
    """
    Slide a window of *window_size* samples over *data* with *step* stride.
    Each window's label is determined by majority vote (constant within a
    single-activity file, so this is just a safety measure).

    Returns
    -------
    X : float32 ndarray, shape (n_windows, window_size, n_features)
    y : int32   ndarray, shape (n_windows,)
    """
    X, y = [], []
    for start in range(0, len(data) - window_size + 1, step):
        end = start + window_size
        window = data[start:end]
        label_vote = int(np.bincount(labels[start:end].astype(int)).argmax())
        X.append(window)
        y.append(label_vote)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def load_recording(path: Path, label: int, target_hz: int = TARGET_HZ):
    """
    Load one CSV and return (raw DataFrame, resampled DataFrame with
    Accel_Mag). Used by main() here and by evaluation/grouped_split.py,
    which windows each recording separately.
    """
    df_raw = load_file(path, label)
    df_rsmp = add_magnitude(resample_df(df_raw, target_hz))
    return df_raw, df_rsmp


def compute_sampling_stats(df: pd.DataFrame) -> dict:
    """
    Return dict of sampling-rate stats for one file's DataFrame.

    Note: Many consecutive rows share timestamps within 1–5 ms (Arduino
    burst-logging artefact). We compute the *effective* average rate as
    1 / mean(dt) — equivalent to total_samples / duration — which is robust
    to these near-duplicate entries. The median Hz uses the same convention,
    as does the min/max (reporting the inter-sample gap in Hz, not the
    arithmetic mean of reciprocals which is dominated by near-zero dt).
    """
    dt = df["time_s"].diff().dropna()
    dt_pos = dt[dt > 0]                      # exclude exact duplicates
    duration = df["time_s"].iloc[-1] - df["time_s"].iloc[0]
    effective_hz = (len(df) - 1) / duration if duration > 0 else 0.0
    return {
        "n_raw_samples": len(df),
        "mean_hz":       float(effective_hz),
        "median_hz":     float(1.0 / dt_pos.median()) if len(dt_pos) else 0.0,
        "min_hz":        float(1.0 / dt_pos.max())    if len(dt_pos) else 0.0,
        "max_hz":        float(1.0 / dt_pos.min())    if len(dt_pos) else 0.0,
        "duration_s":    float(duration),
    }


# ── Main pipeline ──────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load, inspect, resample, and add magnitude ────────────────────────
    all_dfs     = []
    file_report = []

    print("=" * 62)
    print("STEP 1 — Loading and resampling files")
    print("=" * 62)

    for label, filenames in FILES.items():
        for fname in filenames:
            path = DATA_DIR / fname
            if not path.exists():
                print(f"  WARNING: {path} not found — skipping")
                continue

            df_raw, df_rsmp = load_recording(path, label)
            stats   = compute_sampling_stats(df_raw)
            all_dfs.append(df_rsmp)

            report = {
                "file":    fname,
                "label":   LABEL_NAMES[label],
                **stats,
                "resampled_samples": len(df_rsmp),
            }
            file_report.append(report)

            print(
                f"  {fname:<18s}  raw={stats['n_raw_samples']:5d}  "
                f"rate≈{stats['mean_hz']:5.1f} Hz "
                f"(median {stats['median_hz']:.0f} Hz, dur={stats['duration_s']:.0f}s)  "
                f"→  {len(df_rsmp):5d} samples @ {TARGET_HZ} Hz"
            )

    if not all_dfs:
        sys.exit("No data files found. Check DATA_DIR setting.")

    # ── 2. Concatenate all resampled data ────────────────────────────────────
    combined = pd.concat(all_dfs, ignore_index=True)

    n_sit  = int((combined["label"] == 0).sum())
    n_walk = int((combined["label"] == 1).sum())
    print(f"\nTotal combined samples : {len(combined)}")
    print(f"  sitting  : {n_sit}")
    print(f"  walking  : {n_walk}")

    # ── 3. Create sliding windows (on raw, un-normalised data) ───────────────
    print("\n" + "=" * 62)
    print("STEP 2 — Windowing")
    print("=" * 62)

    data_arr   = combined[ALL_FEATURES].values
    labels_arr = combined["label"].values.astype(int)

    X_all, y_all = make_windows(data_arr, labels_arr, WINDOW_SIZE, STEP)

    n_sit_w  = int((y_all == 0).sum())
    n_walk_w = int((y_all == 1).sum())
    print(f"Window size : {WINDOW_SIZE} samples  |  step : {STEP} samples  |  overlap : {OVERLAP*100:.0f}%")
    print(f"Total windows : {len(X_all)}  (sitting={n_sit_w}, walking={n_walk_w})")

    # ── 4. Stratified train / validation split ───────────────────────────────
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_all, y_all,
        test_size=VAL_FRACTION,
        random_state=RANDOM_SEED,
        stratify=y_all,
    )
    print(f"\nTrain : {len(X_train_raw)} windows  |  Val : {len(X_val_raw)} windows  (stratified {int((1-VAL_FRACTION)*100)}/{int(VAL_FRACTION*100)})")

    # ── 5. Compute normalisation params on TRAINING data only ───────────────
    print("\n" + "=" * 62)
    print("STEP 3 — Normalisation (z-score, computed on training set)")
    print("=" * 62)

    # Flatten training windows: (N_train, 50, 7) → (N_train*50, 7)
    train_flat = X_train_raw.reshape(-1, X_train_raw.shape[-1])
    feat_mean  = train_flat.mean(axis=0)   # shape (7,)
    feat_std   = train_flat.std(axis=0)    # shape (7,)

    # Guard against zero std (constant features)
    feat_std = np.where(feat_std == 0, 1.0, feat_std)

    norm_params = {
        "description": (
            "Z-score normalisation parameters computed on the TRAINING "
            "windows only.  Apply to raw IMU readings before inference."
        ),
        "features":    ALL_FEATURES,
        "target_hz":   TARGET_HZ,
        "window_size": WINDOW_SIZE,
        "overlap":     OVERLAP,
        "mean": {f: float(feat_mean[i]) for i, f in enumerate(ALL_FEATURES)},
        "std":  {f: float(feat_std[i])  for i, f in enumerate(ALL_FEATURES)},
    }

    norm_path = OUTPUT_DIR / "norm_params.json"
    with open(norm_path, "w") as fp:
        json.dump(norm_params, fp, indent=2)

    col_w = max(len(f) for f in ALL_FEATURES) + 2
    print(f"{'Feature':<{col_w}}  {'Mean':>10}  {'Std':>10}")
    print("-" * (col_w + 24))
    for i, f in enumerate(ALL_FEATURES):
        print(f"  {f:<{col_w}}  {feat_mean[i]:>10.4f}  {feat_std[i]:>10.4f}")
    print(f"\nSaved → {norm_path}")

    # ── 6. Apply normalisation ───────────────────────────────────────────────
    X_train_n = (X_train_raw - feat_mean) / feat_std
    X_val_n   = (X_val_raw   - feat_mean) / feat_std
    X_all_n   = (X_all       - feat_mean) / feat_std

    # ── 7. Save numpy arrays ─────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("STEP 4 — Saving arrays")
    print("=" * 62)

    saves = [
        ("X_windows.npy", X_all_n),
        ("y_labels.npy",  y_all),
        ("X_train.npy",   X_train_n),
        ("X_val.npy",     X_val_n),
        ("y_train.npy",   y_train),
        ("y_val.npy",     y_val),
    ]
    for fname, arr in saves:
        out = OUTPUT_DIR / fname
        np.save(out, arr)
        print(f"  {fname:<20s}  shape={str(arr.shape):<20}  dtype={arr.dtype}")

    print(f"\nAll outputs written to: {OUTPUT_DIR}")
    print("\nDone.")


if __name__ == "__main__":
    main()
