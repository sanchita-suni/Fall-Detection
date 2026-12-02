#!/usr/bin/env python3
"""
Train the autoencoder variants on SisFall ADLs, by subject, and score every window.

Protocol (no person is in more than one of train / validation / test):
  - The 23 young adults (SA01-SA23) are split 13 / 4 / 6 into train /
    validation / test subjects, 5 times, with numpy default_rng(seed) for
    seed in 0..4.
  - Each model is trained only on ADL windows of the training subjects.
    Z-score statistics come from those windows only. Early stopping and LR
    reduction monitor the validation subjects' ADL windows (never falls,
    never test subjects).
  - Windows: 50 samples at 20 Hz (2.5 s), step 25 (50 % overlap), cut per
    trial so no window spans two trials.
  - Hyperparameters as training/train_autoencoder.py: Adam 1e-3, MSE,
    50 epochs, batch 32, EarlyStopping(patience 10, restore best),
    ReduceLROnPlateau(0.5, patience 5). Architecture from build_autoencoder.

Models:
  ae_16_8_4        deployed architecture, 7 features [ax ay az gx gy gz |a|]
  ae_32_16_8       the hyperparameter sweep's best, same 7 features
  ae_16_8_4_mag    deployed architecture on [|a|, |gyro|] only (orientation-free)

Score = per-window reconstruction MSE in normalised units, as in the firmware.
Writes data/external/sisfall_cache/scores.npz (git-ignored); evaluate.py
turns it into evaluation/results/sisfall.json.

Usage: python evaluation/sisfall/train.py
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

import loader  # noqa: E402
from training import train_autoencoder as ta  # noqa: E402

SCORES = loader.CACHE_DIR / "scores.npz"
WINDOW, STEP = 50, 25
SEEDS = [0, 1, 2, 3, 4]
N_TRAIN, N_VAL, N_TEST = 13, 4, 6
SA_SUBJECTS = [f"SA{i:02d}" for i in range(1, 24)]

MODELS = {
    "ae_16_8_4": {"filters": (16, 8, 4), "features": "all7"},
    "ae_32_16_8": {"filters": (32, 16, 8), "features": "all7"},
    "ae_16_8_4_mag": {"filters": (16, 8, 4), "features": "mag2"},
}


def make_splits():
    splits = []
    for seed in SEEDS:
        perm = np.random.default_rng(seed).permutation(SA_SUBJECTS)
        splits.append({
            "seed": seed,
            "train": sorted(perm[:N_TRAIN].tolist()),
            "val": sorted(perm[N_TRAIN:N_TRAIN + N_VAL].tolist()),
            "test": sorted(perm[N_TRAIN + N_VAL:].tolist()),
        })
    return splits


def windows_of(trials):
    """Stack windows of every trial; return X (N, 50, 7), trial index, start sample."""
    X, tid, start = [], [], []
    for i, t in enumerate(trials):
        for s in range(0, len(t) - WINDOW + 1, STEP):
            X.append(t[s:s + WINDOW])
            tid.append(i)
            start.append(s)
    return np.asarray(X, np.float32), np.asarray(tid, np.int32), np.asarray(start, np.int32)


def feature_view(X, kind):
    if kind == "all7":
        return X
    amag = X[..., 6:7]
    gmag = np.linalg.norm(X[..., 3:6], axis=-1, keepdims=True)
    return np.concatenate([amag, gmag], axis=-1)


def train_one(X_fit, X_mon, filters, seed):
    keras.utils.set_random_seed(seed)
    model = ta.build_autoencoder(n_features=X_fit.shape[-1], filters=filters, kernels=ta.KERNELS)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=ta.LEARNING_RATE), loss="mse")
    cb = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ]
    h = model.fit(X_fit, X_fit, validation_data=(X_mon, X_mon), epochs=ta.EPOCHS,
                  batch_size=ta.BATCH_SIZE, callbacks=cb, verbose=0, shuffle=True)
    return model, h


def main():
    tf.config.experimental.enable_op_determinism()
    d = loader.load()
    X_all, w_trial, w_start = windows_of(d["trials"])
    subj = d["subject"].astype(str)[w_trial]
    is_adl = np.char.startswith(d["activity"].astype(str)[w_trial], "D")
    print(f"{len(X_all)} windows from {len(d['trials'])} trials")

    splits = make_splits()
    scores, meta = {}, {}
    for k, sp in enumerate(splits):
        fit_mask = is_adl & np.isin(subj, sp["train"])
        mon_mask = is_adl & np.isin(subj, sp["val"])
        for name, cfg in MODELS.items():
            t0 = time.time()
            Xv = feature_view(X_all, cfg["features"])
            flat = Xv[fit_mask].reshape(-1, Xv.shape[-1])
            mean, std = flat.mean(0), flat.std(0)
            std = np.where(std == 0, 1.0, std)
            Xn = ((Xv - mean) / std).astype(np.float32)
            model, h = train_one(Xn[fit_mask], Xn[mon_mask], cfg["filters"], seed=sp["seed"])
            recon = model.predict(Xn, batch_size=1024, verbose=0)
            s = np.mean((Xn - recon) ** 2, axis=(1, 2)).astype(np.float32)
            scores[f"split{k}_{name}"] = s
            meta[f"split{k}_{name}"] = {
                "epochs": len(h.history["loss"]),
                "best_val_loss": round(float(min(h.history["val_loss"])), 4),
                "params": int(model.count_params()),
                "n_fit_windows": int(fit_mask.sum()),
                "n_monitor_windows": int(mon_mask.sum()),
                "seconds": round(time.time() - t0, 1),
            }
            print(f"split {k} {name:<14} {meta[f'split{k}_{name}']}", flush=True)

    loader.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SCORES, w_trial=w_trial, w_start=w_start,
                        splits=json.dumps(splits), meta=json.dumps(meta), **scores)
    print(f"Wrote {SCORES}")


if __name__ == "__main__":
    main()
