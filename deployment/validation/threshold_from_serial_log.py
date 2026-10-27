#!/usr/bin/env python3
"""
Summarise on-device anomaly scores from a saved Serial Monitor log and suggest a
device-specific threshold.

Record a log while the wearer does only NORMAL activity (sitting, walking) with
the board worn exactly as during data collection, then:
    python deployment/validation/threshold_from_serial_log.py normal_log.txt [--percentile 99]

Lines parsed: "win=<n> score=<float> ..." printed by FallDetection.ino.
The suggestion is the chosen percentile of NORMAL scores -- the same rule
training/train_autoencoder.py used (p99). It says nothing about fall recall,
which still has to be checked with safe, controlled tests.
"""
import argparse
import re
import sys

import numpy as np

PAT = re.compile(r"win=(\d+)\s+score=([0-9.]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--current", type=float, default=0.7799)
    a = ap.parse_args()

    scores = np.array([float(m.group(2)) for line in open(a.log, errors="ignore")
                       if (m := PAT.search(line))])
    if len(scores) < 50:
        sys.exit(f"only {len(scores)} scored windows found; record at least ~5 minutes")
    print(f"windows: {len(scores)}  (~{len(scores) * 1.25 / 60:.1f} min)")
    for p in (50, 90, 95, 99, 99.5):
        print(f"  p{p:<5}: {np.percentile(scores, p):.4f}")
    print(f"fraction above current threshold {a.current}: {(scores > a.current).mean():.3%}")
    print(f"suggested threshold (p{a.percentile:g} of normal): {np.percentile(scores, a.percentile):.4f}")
    print("Set it live with 't<value>' in the Serial Monitor, or edit ANOMALY_THRESHOLD_DEFAULT.")


if __name__ == "__main__":
    main()
