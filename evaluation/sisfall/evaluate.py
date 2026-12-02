#!/usr/bin/env python3
"""
Evaluate fall detectors on SisFall under identical subject splits.

Inputs: data/external/sisfall_cache/trials_20hz.npz (loader.py) and
        data/external/sisfall_cache/scores.npz (train.py).
Output: evaluation/results/sisfall.json and figures in evaluation/figures/.

Detectors
  ae_16_8_4       autoencoder, deployed architecture, 7 features
  ae_32_16_8      autoencoder, the sweep's best, 7 features
  rule            peak |a| followed by stillness (below)
  ae_16_8_4_mag   extra row: deployed architecture on |a| and |gyro| only

Rule baseline. For each 20 Hz sample t: still(t) = std(|a|[t+0.5 s : t+2.0 s])
< T2 (needs the full look-ahead inside the trial). Sample score = |a|[t] if
still(t) else 0. Window score = max sample score in the window. Comparing the
window score with T1 is "peak |a| > T1 followed by low movement". The rule's
alarm time is the window end + 2.0 s (the look-ahead it needs).

Thresholds, chosen on validation subjects only
  For every detector and target false-alarm rate (1 %, 5 % of validation
  subjects' ADL windows), the threshold is that quantile of the validation
  ADL window scores. The autoencoders see no falls at any stage. The rule has
  one more knob, T2: for each target it is picked from a fixed grid to
  maximise event recall on the validation subjects' falls. So the rule uses
  validation falls for tuning and the autoencoders do not; this favours the
  rule and is reported as such.

Alerts (same for every detector, copied from FallDetection.ino)
  streak = streak + 1 if window score > threshold else 0
  alert if streak >= K and no alert in the last 10 s; then streak = 0.
  K = 2 (firmware default) and K = 1 are both reported. Window times are
  window end times; the hop is 25 samples (1.25 s).

Metrics
  Event level
    - A fall trial is detected if an alert fires between 2.5 s before and
      6.0 s after the impact (the 200 Hz sample with the largest |a|).
      Recall overall and per fall type (F01-F15).
    - False alarms on ADL trials: alerts per trial and per hour of ADL.
  Window level
    - Positives: windows of fall trials that contain the impact sample.
      Negatives: all ADL windows. Other fall-trial windows are excluded.
    - ROC-AUC and PR-AUC (average precision; depends on the positive
      share, which is reported), and window recall at each target.
  Test sets: held-out young adults (falls and ADLs). Separately: ADLs of
  all 15 elderly subjects (false-alarm check) and SE06's falls.
  Every number is the mean (and std) over the 5 splits.

Usage: python evaluation/sisfall/evaluate.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import loader  # noqa: E402
from train import SCORES, STEP, WINDOW  # noqa: E402

RESULTS = ROOT / "evaluation" / "results" / "sisfall.json"
FIG_DIR = ROOT / "evaluation" / "figures"
FS = loader.FS

TARGETS = [0.01, 0.05]
KS = [2, 1]
COOLDOWN_S = 10.0
DETECT_BEFORE_S, DETECT_AFTER_S = 2.5, 6.0
RULE_LOOK = (10, 40)          # samples after t: 0.5 s to 2.0 s
RULE_DELAY_S = RULE_LOOK[1] / FS
T2_GRID = [0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, np.inf]

AE_MODELS = ["ae_16_8_4", "ae_32_16_8", "ae_16_8_4_mag"]
DETECTORS = ["ae_16_8_4", "ae_32_16_8", "rule", "ae_16_8_4_mag"]
LABELS = {
    "ae_16_8_4": "Autoencoder 16-8-4 (deployed arch.)",
    "ae_32_16_8": "Autoencoder 32-16-8 (sweep best)",
    "rule": "Rule: impact + stillness",
    "ae_16_8_4_mag": "Autoencoder 16-8-4, |a| and |gyro| only",
}
COLORS = {"ae_16_8_4": "#257de0", "ae_32_16_8": "#f47230", "rule": "#00b894", "ae_16_8_4_mag": "#f2a600"}
FALL_CODES = [f"F{i:02d}" for i in range(1, 16)]


# ----------------------------------------------------------------- data
class Data:
    def __init__(self):
        d = loader.load()
        z = np.load(SCORES)
        self.splits = json.loads(str(z["splits"]))
        self.train_meta = json.loads(str(z["meta"]))
        self.scores = {k: z[k] for k in z.files if k.startswith("split")}
        self.w_trial, self.w_start = z["w_trial"], z["w_start"]
        self.trials = d["trials"]
        self.activity = d["activity"].astype(str)
        self.subject = d["subject"].astype(str)
        self.peak_idx = d["peak_idx"]
        self.is_fall_trial = np.char.startswith(self.activity, "F")
        self.trial_hours = np.array([len(t) for t in self.trials]) / FS / 3600
        self.w_end_s = (self.w_start + WINDOW) / FS
        pk = self.peak_idx[self.w_trial]
        self.w_has_impact = (self.w_start <= pk) & (pk < self.w_start + WINDOW)
        self.w_is_adl = ~self.is_fall_trial[self.w_trial]
        # windows of each trial, in time order
        order = np.lexsort((self.w_start, self.w_trial))
        bounds = np.searchsorted(self.w_trial[order], np.arange(len(self.trials) + 1))
        self.trial_windows = [order[bounds[i]:bounds[i + 1]] for i in range(len(self.trials))]

    def trial_mask(self, subjects, falls):
        return np.isin(self.subject, subjects) & (self.is_fall_trial == falls)


def rule_window_scores(D, t2):
    out = np.zeros(len(D.w_trial), np.float32)
    a0, a1 = RULE_LOOK
    for i, t in enumerate(D.trials):
        amag = t[:, 6].astype(np.float64)
        n = len(amag)
        sample = np.zeros(n)
        if n > a1:
            # rolling std of amag[t+a0 : t+a1] for every t with full look-ahead
            seg = np.lib.stride_tricks.sliding_window_view(amag[a0:], a1 - a0)[: n - a1]
            still = seg.std(axis=1) < t2
            sample[: n - a1] = np.where(still, amag[: n - a1], 0.0)
        for w in D.trial_windows[i]:
            s = D.w_start[w]
            out[w] = sample[s:s + WINDOW].max()
    return out


# ------------------------------------------------------------- alerting
def alerts_for_trial(scores_w, end_s, thr, k, delay_s):
    """Firmware state machine over one trial's windows. Returns alert times (s)."""
    streak, last, out = 0, None, []
    for sc, t in zip(scores_w, end_s):
        streak = streak + 1 if sc > thr else 0
        cooling = last is not None and (t - last) < COOLDOWN_S
        if streak >= k and not cooling:
            out.append(t + delay_s)
            last = t
            streak = 0
    return out


def event_eval(D, scores, trial_idx, thr, k, delay_s):
    """Per-trial alert lists for the given trials."""
    res = {}
    for i in trial_idx:
        w = D.trial_windows[i]
        res[i] = alerts_for_trial(scores[w], D.w_end_s[w], thr, k, delay_s)
    return res


def fall_detected(D, i, alerts):
    pt = D.peak_idx[i] / FS
    return any(pt - DETECT_BEFORE_S <= a <= pt + DETECT_AFTER_S for a in alerts)


def fall_summary(D, scores, trial_idx, thr, k, delay_s):
    al = event_eval(D, scores, trial_idx, thr, k, delay_s)
    det = {i: fall_detected(D, i, a) for i, a in al.items()}
    per_type = {}
    for code in FALL_CODES:
        idx = [i for i in trial_idx if D.activity[i] == code]
        if idx:
            per_type[code] = float(np.mean([det[i] for i in idx]))
    return {
        "recall": float(np.mean(list(det.values()))) if det else None,
        "recall_any_alert_in_trial": float(np.mean([len(a) > 0 for a in al.values()])) if al else None,
        "per_type": per_type,
        "n_trials": len(trial_idx),
    }


def adl_summary(D, scores, trial_idx, thr, k, delay_s):
    al = event_eval(D, scores, trial_idx, thr, k, delay_s)
    n_alerts = sum(len(a) for a in al.values())
    hours = float(D.trial_hours[trial_idx].sum())
    return {
        "false_alarms_per_trial": n_alerts / len(trial_idx),
        "share_of_trials_with_false_alarm": float(np.mean([len(a) > 0 for a in al.values()])),
        "false_alarms_per_hour": n_alerts / hours,
        "n_trials": len(trial_idx),
        "hours": hours,
    }


# ----------------------------------------------------------- evaluation
def windows_of_trials(D, trial_idx):
    return np.isin(D.w_trial, trial_idx)


def threshold_at(scores_val_adl, far):
    return float(np.quantile(scores_val_adl, 1 - far))


def evaluate_split(D, k_split, rule_cache):
    sp = D.splits[k_split]
    tr = {
        "val_adl": np.where(D.trial_mask(sp["val"], False))[0],
        "val_fall": np.where(D.trial_mask(sp["val"], True))[0],
        "test_adl": np.where(D.trial_mask(sp["test"], False))[0],
        "test_fall": np.where(D.trial_mask(sp["test"], True))[0],
        "se_adl": np.where(np.char.startswith(D.subject, "SE") & ~D.is_fall_trial)[0],
        "se06_fall": np.where((D.subject == "SE06") & D.is_fall_trial)[0],
    }
    wv = windows_of_trials(D, tr["val_adl"])
    wt_neg = windows_of_trials(D, tr["test_adl"])
    wt_pos = windows_of_trials(D, tr["test_fall"]) & D.w_has_impact

    out = {}
    for det in DETECTORS:
        res = {"targets": {}}
        if det == "rule":
            # one T2 per target, chosen on validation falls; AUC uses the 5 % choice
            per_target_scores = {}
            for far in TARGETS:
                best = None
                for t2 in T2_GRID:
                    s = rule_cache[t2]
                    thr = threshold_at(s[wv], far)
                    rec = fall_summary(D, s, tr["val_fall"], thr, 2, RULE_DELAY_S)["recall"]
                    if best is None or rec > best[0] + 1e-12:
                        best = (rec, t2, thr)
                per_target_scores[far] = (best[1], best[2])
            delay = RULE_DELAY_S
        else:
            s_ae = D.scores[f"split{k_split}_{det}"]
            delay = 0.0

        for far in TARGETS:
            if det == "rule":
                t2, thr = per_target_scores[far]
                s = rule_cache[t2]
            else:
                s, t2 = s_ae, None
                thr = threshold_at(s[wv], far)
            r = {
                "threshold": thr,
                "val_adl_window_far_achieved": float((s[wv] > thr).mean()),
                "test_adl_window_far": float((s[wt_neg] > thr).mean()),
                "test_impact_window_recall": float((s[wt_pos] > thr).mean()),
            }
            if t2 is not None:
                r["rule_stillness_std_T2_g"] = None if np.isinf(t2) else t2
            for k in KS:
                r[f"k{k}"] = {
                    "test_falls": fall_summary(D, s, tr["test_fall"], thr, k, delay),
                    "test_adl": adl_summary(D, s, tr["test_adl"], thr, k, delay),
                    "elderly_adl": adl_summary(D, s, tr["se_adl"], thr, k, delay),
                    "se06_falls": fall_summary(D, s, tr["se06_fall"], thr, k, delay),
                }
            res["targets"][f"{int(far * 100)}pct"] = r

        s_auc = rule_cache[per_target_scores[0.05][0]] if det == "rule" else s_ae
        y = np.r_[np.ones(wt_pos.sum()), np.zeros(wt_neg.sum())]
        sc = np.r_[s_auc[wt_pos], s_auc[wt_neg]]
        res["roc_auc"] = float(roc_auc_score(y, sc))
        res["pr_auc"] = float(average_precision_score(y, sc))
        res["positive_share"] = float(y.mean())
        fpr, tpr, _ = roc_curve(y, sc)
        res["_roc"] = (fpr, tpr)
        res["_scores"] = (s_auc[wt_neg], s_auc[wt_pos])
        out[det] = res
    return out


# ------------------------------------------------------------ aggregate
def mean_std(vals):
    v = np.array([x for x in vals if x is not None], float)
    if v.size == 0:
        return None
    return {"mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4)}


def aggregate(per_split):
    """Turn 5 nested per-split dicts into the same structure with mean/std leaves."""
    first = per_split[0]
    if isinstance(first, dict):
        keys = first.keys()
        return {k: aggregate([p[k] for p in per_split if k in p]) for k in keys if not str(k).startswith("_")}
    if isinstance(first, (int, float, np.floating)) or first is None:
        return mean_std(per_split)
    return first


# --------------------------------------------------------------- figures
def style_standard(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def mean_roc(rocs, grid):
    return np.mean([np.interp(grid, f, t) for f, t in rocs], axis=0)


def fig_roc(per_split, agg, path, portfolio=None):
    grid = np.logspace(-3, 0, 400)
    dets = DETECTORS[:3] if portfolio is None else portfolio["dets"]
    fig, ax = plt.subplots(figsize=(7, 6) if portfolio is None else (16, 9),
                           dpi=150 if portfolio is None else 100)
    styles = ["-", "--", ":"]
    for j, det in enumerate(dets):
        tpr = mean_roc([p[det]["_roc"] for p in per_split], grid)
        auc = agg[det]["roc_auc"]["mean"]
        color = COLORS[det] if portfolio is None else portfolio["colors"][j]
        ax.plot(grid, tpr, color=color, linewidth=2 if portfolio is None else 3.5,
                linestyle=styles[j], label=f"{LABELS[det]}  (AUC {auc:.3f})")
    ref = "#9c9c9c" if portfolio is None else portfolio["muted"]
    ax.plot(grid, grid, color=ref, linewidth=1, linestyle=(0, (2, 3)))
    for far in TARGETS:
        ax.axvline(far, color=ref, linewidth=1, alpha=0.6)
        ax.text(far, 1.02, f"{far:.0%} FAR", color=ref, ha="center", va="bottom",
                fontsize=9 if portfolio is None else 13)
    ax.set_xscale("log")
    ax.set_xlabel("False-alarm rate on ADL windows (log scale)")
    ax.set_ylabel("Share of impact windows detected")
    ax.set_title("SisFall, held-out subjects: window-level ROC (mean of 5 splits)", pad=22)
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(0, 1.01)
    if portfolio is None:
        style_standard(ax)
        ax.legend(loc="lower right", frameon=False)
    else:
        apply_portfolio(fig, ax, portfolio)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def fig_per_type(agg, path, target="5pct", portfolio=None):
    dets = DETECTORS[:3] if portfolio is None else portfolio["dets"]
    x = np.arange(len(FALL_CODES))
    width = 0.8 / len(dets)
    fig, ax = plt.subplots(figsize=(12, 5) if portfolio is None else (16, 8),
                           dpi=150 if portfolio is None else 100)
    hatches = ["", "//", ".."]
    for j, det in enumerate(dets):
        pt = agg[det]["targets"][target]["k2"]["test_falls"]["per_type"]
        m = np.array([pt[c]["mean"] for c in FALL_CODES])
        sd = np.array([pt[c]["std"] for c in FALL_CODES])
        color = COLORS[det] if portfolio is None else portfolio["colors"][j]
        edge = "white" if portfolio is None else portfolio["bg"]
        yerr = np.vstack([np.minimum(sd, m), np.minimum(sd, 1 - m)])
        ax.bar(x + (j - (len(dets) - 1) / 2) * width, m, width * 0.92, yerr=yerr,
               color=color, edgecolor=edge, linewidth=0, hatch=hatches[j],
               error_kw={"elinewidth": 1, "ecolor": "#666666" if portfolio is None else portfolio["muted"]},
               label=LABELS[det])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{loader.FALL_NAMES[c]}" for c in FALL_CODES],
                       rotation=60, ha="right", fontsize=8 if portfolio is None else 11)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Fall trials detected (2-window rule)")
    ax.set_title(f"SisFall recall per fall type at {target.replace('pct', '%')} ADL false-alarm rate "
                 "(held-out subjects, mean and std of 5 splits)")
    if portfolio is None:
        style_standard(ax)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=3)
    else:
        apply_portfolio(fig, ax, portfolio)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def fig_scores(per_split, agg, path):
    neg = np.concatenate([p["ae_16_8_4"]["_scores"][0] for p in per_split])
    pos = np.concatenate([p["ae_16_8_4"]["_scores"][1] for p in per_split])
    bins = np.logspace(np.log10(max(1e-3, min(neg.min(), pos.min()))), np.log10(max(neg.max(), pos.max())), 80)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.hist(neg, bins=bins, weights=np.full(len(neg), 1 / len(neg)), alpha=0.65,
            color=COLORS["ae_16_8_4"], label=f"ADL windows (n={len(neg):,})")
    ax.hist(pos, bins=bins, weights=np.full(len(pos), 1 / len(pos)), alpha=0.65,
            color=COLORS["ae_32_16_8"], label=f"Impact windows from falls (n={len(pos):,})")
    for t, ls in (("1pct", "--"), ("5pct", ":")):
        thr = agg["ae_16_8_4"]["targets"][t]["threshold"]["mean"]
        ax.axvline(thr, color="#333333", linestyle=ls, linewidth=1,
                   label=f"threshold at {t.replace('pct', '%')} ADL FAR (mean {thr:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("Reconstruction MSE (log scale)")
    ax.set_ylabel("Share of windows per bin")
    ax.set_title("Autoencoder 16-8-4 on SisFall: held-out subjects, 5 splits pooled")
    style_standard(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


PORTFOLIO = {
    "bg": "#133524", "text": "#DCE6E0", "muted": "#9DB8AC",
    "colors": ["#D6BE8A", "#E3A497", "#9DB8AC"],
}


def apply_portfolio(fig, ax, p):
    fig.set_facecolor(p["bg"])
    ax.set_facecolor(p["bg"])
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(p["muted"])
    ax.tick_params(colors=p["muted"], labelsize=12)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(p["text"])
    ax.xaxis.label.set_color(p["text"])
    ax.yaxis.label.set_color(p["text"])
    ax.xaxis.label.set_fontsize(15)
    ax.yaxis.label.set_fontsize(15)
    ax.title.set_color(p["text"])
    ax.title.set_fontsize(17)
    ax.grid(True, color=p["muted"], alpha=0.15, linewidth=0.8)
    ax.set_axisbelow(True)
    if p.get("legend_loc") == "above":
        leg = ax.legend(frameon=False, fontsize=13, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=3)
    else:
        leg = ax.legend(frameon=False, fontsize=13, loc=p.get("legend_loc", "best"))
    for t in leg.get_texts():
        t.set_color(p["text"])


# ------------------------------------------------------------------ main
def round_floats(o, nd=4):
    if isinstance(o, dict):
        return {k: round_floats(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [round_floats(v, nd) for v in o]
    if isinstance(o, float):
        return round(o, nd)
    return o


def main():
    D = Data()
    print("Computing rule scores for the T2 grid ...", flush=True)
    rule_cache = {t2: rule_window_scores(D, t2) for t2 in T2_GRID}
    per_split = []
    for k in range(len(D.splits)):
        per_split.append(evaluate_split(D, k, rule_cache))
        print(f"split {k} done: " + ", ".join(
            f"{d} AUC {per_split[-1][d]['roc_auc']:.3f} rec@5% "
            f"{per_split[-1][d]['targets']['5pct']['k2']['test_falls']['recall']:.3f}" for d in DETECTORS), flush=True)
    agg = aggregate(per_split)

    rule_t2 = {t: [p["rule"]["targets"][t]["rule_stillness_std_T2_g"] for p in per_split] for t in ("1pct", "5pct")}
    out = {
        "description": "SisFall benchmark of the project's method. Mean/std over 5 subject splits. "
                       "See evaluation/sisfall/evaluate.py docstring for every definition.",
        "dataset": {
            "name": "SisFall", "citation": "Sucerquia, Lopez, Vargas-Bonilla. Sensors 17(1):198, 2017. doi:10.3390/s17010198",
            "licence": "CC BY 4.0 (official project page)",
            **loader.sanity_report(loader.load()),
        },
        "protocol": {
            "splits": D.splits,
            "window_samples": WINDOW, "step_samples": STEP, "fs_hz": FS,
            "targets_val_adl_window_far": TARGETS, "consecutive_k": KS,
            "cooldown_s": COOLDOWN_S,
            "detection_window_s": [-DETECT_BEFORE_S, DETECT_AFTER_S],
            "rule": {"lookahead_s": [RULE_LOOK[0] / FS, RULE_LOOK[1] / FS],
                     "T2_grid_g": [None if np.isinf(t) else t for t in T2_GRID],
                     "T2_chosen_per_split": rule_t2,
                     "note": "T1 set by the validation ADL FAR target; T2 chosen to maximise validation-subject fall recall. The autoencoders use no fall data."},
        },
        "training": D.train_meta,
        "detectors": {d: LABELS[d] for d in DETECTORS},
        "results": agg,
        "per_split": [{d: {kk: vv for kk, vv in p[d].items() if not kk.startswith("_")} for d in DETECTORS}
                      for p in per_split],
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(round_floats(out), indent=1) + "\n")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_roc(per_split, agg, FIG_DIR / "sisfall_roc.png")
    fig_per_type(agg, FIG_DIR / "sisfall_recall_per_fall_type.png")
    fig_scores(per_split, agg, FIG_DIR / "sisfall_ae_score_distribution.png")
    pf = dict(PORTFOLIO, dets=["ae_16_8_4", "rule"], legend_loc="lower right")
    fig_roc(per_split, agg, FIG_DIR / "sisfall_roc_portfolio.png", portfolio=pf)
    fig_per_type(agg, FIG_DIR / "sisfall_recall_per_fall_type_portfolio.png",
                 portfolio=dict(pf, legend_loc="above"))
    print(f"Wrote {RESULTS} and figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
