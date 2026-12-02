#!/usr/bin/env python3
"""
SisFall loader: raw counts -> physical units -> 20 Hz -> cached per-trial arrays.

File format, from the dataset's own Readme.txt (data/external/SisFall/):
  - one file per trial, <ACTIVITY>_<SUBJECT>_<TRIAL>.txt, e.g. F05_SA01_R04.txt
  - 9 comma-separated integer columns per row, row ends with ';', 200 Hz
      cols 1-3  ADXL345 accel X/Y/Z   (13-bit, +-16 g)
      cols 4-6  ITG3200 gyro  X/Y/Z   (16-bit, +-2000 deg/s)
      cols 7-9  MMA8451Q accel X/Y/Z  (14-bit, +-8 g)   [not used here]
  - conversion: value = (2 * range / 2**resolution) * raw
      ADXL345: 32 / 8192  = 1/256  g per count
      ITG3200: 4000 / 65536 = 0.0610 deg/s per count
    (The ITG3200 datasheet sensitivity is 14.375 LSB/(deg/s), i.e. 0.0696
    deg/s per count, about 14 % larger. We follow the dataset Readme, as
    asked; gyro values may therefore be about 12 % low in absolute terms.
    This only matters for comparing magnitudes with our own board.)

Features match the project's pipeline: [ax, ay, az, gx, gy, gz, |a|] in g
and deg/s. 200 Hz -> 20 Hz with scipy.signal.resample_poly (FIR low-pass
then decimate by 10). |a| is computed after decimation, as preprocess.py
computes it after resampling and the firmware computes it per 20 Hz sample.

Run directly to build the cache and print sanity checks:
  python evaluation/sisfall/loader.py
Cache: data/external/sisfall_cache/trials_20hz.npz (git-ignored).
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "external" / "SisFall"
CACHE_DIR = ROOT / "data" / "external" / "sisfall_cache"
CACHE = CACHE_DIR / "trials_20hz.npz"

FS_RAW = 200
FS = 20
DECIM = FS_RAW // FS
ACC_SCALE = (2 * 16) / 2 ** 13      # g per count, ADXL345
GYR_SCALE = (2 * 2000) / 2 ** 16    # deg/s per count, ITG3200
FEATURES = ["ax", "ay", "az", "gx", "gy", "gz", "amag"]
NAME_RE = re.compile(r"^(?P<act>[DF]\d{2})_(?P<subj>S[AE]\d{2})_R(?P<trial>\d{2})\.txt$")

FALL_NAMES = {
    "F01": "Fwd, walking, slip", "F02": "Back, walking, slip", "F03": "Lateral, walking, slip",
    "F04": "Fwd, walking, trip", "F05": "Fwd, jogging, trip", "F06": "Vertical, walking, faint",
    "F07": "Walking faint, hands on table", "F08": "Fwd, getting up", "F09": "Lateral, getting up",
    "F10": "Fwd, sitting down", "F11": "Back, sitting down", "F12": "Lateral, sitting down",
    "F13": "Fwd, while seated, faint", "F14": "Back, while seated, faint",
    "F15": "Lateral, while seated, faint",
}


def read_raw(path: Path) -> np.ndarray:
    """(N, 9) int array of raw counts. ';' ends each row, so treat it as a comment."""
    df = pd.read_csv(path, header=None, comment=";", skipinitialspace=True)
    arr = df.to_numpy()
    if arr.shape[1] != 9:
        raise ValueError(f"{path.name}: expected 9 columns, got {arr.shape[1]}")
    return arr.astype(np.float64)


def to_units(raw: np.ndarray) -> np.ndarray:
    """(N, 6): ADXL345 accel in g, ITG3200 gyro in deg/s."""
    return np.hstack([raw[:, 0:3] * ACC_SCALE, raw[:, 3:6] * GYR_SCALE])


def process_file(path: Path):
    m = NAME_RE.match(path.name)
    units = to_units(read_raw(path))
    amag_raw = np.linalg.norm(units[:, 0:3], axis=1)
    dec = resample_poly(units, up=1, down=DECIM, axis=0)
    amag = np.linalg.norm(dec[:, 0:3], axis=1, keepdims=True)
    x = np.hstack([dec, amag]).astype(np.float32)
    return {
        "name": path.stem, "activity": m["act"], "subject": m["subj"], "trial": int(m["trial"]),
        "x": x,
        # impact = sample of peak |a| at 200 Hz, mapped to the 20 Hz index
        "peak_idx": int(np.argmax(amag_raw) // DECIM),
        "peak_amag_raw": float(amag_raw.max()),
        # first 0.5 s at 200 Hz: most trials start with the subject still
        "start_amag_median": float(np.median(amag_raw[:100])),
    }


def build_cache():
    files = sorted(p for p in RAW_DIR.glob("S[AE][0-9][0-9]/*.txt") if NAME_RE.match(p.name))
    if not files:
        sys.exit(f"No SisFall files in {RAW_DIR}. Run evaluation/sisfall/download.py first.")
    with ProcessPoolExecutor() as ex:
        trials = list(ex.map(process_file, files, chunksize=32))
    lengths = np.array([len(t["x"]) for t in trials])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE,
        x=np.concatenate([t["x"] for t in trials]),
        offsets=np.concatenate([[0], np.cumsum(lengths)]),
        name=np.array([t["name"] for t in trials]),
        activity=np.array([t["activity"] for t in trials]),
        subject=np.array([t["subject"] for t in trials]),
        trial=np.array([t["trial"] for t in trials]),
        peak_idx=np.array([t["peak_idx"] for t in trials]),
        peak_amag_raw=np.array([t["peak_amag_raw"] for t in trials]),
        start_amag_median=np.array([t["start_amag_median"] for t in trials]),
    )
    return load()


def load():
    """Dict of arrays plus a list of per-trial (T, 7) arrays under 'trials'."""
    if not CACHE.exists():
        return build_cache()
    z = dict(np.load(CACHE))
    off = z.pop("offsets")
    x = z.pop("x")
    z["trials"] = [x[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    return z


def sanity_report(d):
    act, subj = d["activity"], d["subject"]
    is_fall = np.char.startswith(act.astype(str), "F")
    is_sa = np.char.startswith(subj.astype(str), "SA")
    rest = d["start_amag_median"]
    out = {
        "n_trials": int(len(act)),
        "n_adl_trials_SA": int((~is_fall & is_sa).sum()),
        "n_fall_trials_SA": int((is_fall & is_sa).sum()),
        "n_adl_trials_SE": int((~is_fall & ~is_sa).sum()),
        "n_fall_trials_SE06": int((is_fall & ~is_sa).sum()),
        "median_amag_first_0.5s_g": round(float(np.median(rest)), 3),
        "iqr_amag_first_0.5s_g": [round(float(np.percentile(rest, 25)), 3),
                                  round(float(np.percentile(rest, 75)), 3)],
        "median_peak_amag_falls_200hz_g": round(float(np.median(d["peak_amag_raw"][is_fall])), 2),
        "median_peak_amag_adl_200hz_g": round(float(np.median(d["peak_amag_raw"][~is_fall])), 2),
        "hours_adl_SA": round(sum(len(t) for t, f, s in zip(d["trials"], is_fall, is_sa) if not f and s) / FS / 3600, 2),
        "hours_adl_SE": round(sum(len(t) for t, f, s in zip(d["trials"], is_fall, is_sa) if not f and not s) / FS / 3600, 2),
    }
    return out


if __name__ == "__main__":
    import json
    d = build_cache()
    print(json.dumps(sanity_report(d), indent=2))
