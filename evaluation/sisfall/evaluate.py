#!/usr/bin/env python3
"""
Evaluate fall detectors on SisFall under identical subject splits.

Inputs: data/external/sisfall_cache/trials_20hz.npz (loader.py) and
        data/external/sisfall_cache/scores.npz (train.py).
Output: evaluation/results/sisfall.json and figures in evaluation/figures/.

Detectors
  ae_16_8_4       autoencoder, deployed architecture, 7 features
  ae_32_16_8      autoencoder, the sweep's best, 7 features
  rule_tuned_with_falls   peak |a| followed by stillness (below), T2 tuned on falls
  rule_adl_only           the same rule, T1 and T2 tuned on ADLs only
  rule_impact_only        |a| peak only (no stillness check), tuned on ADLs only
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
  one more knob, T2, chosen in two ways:
    rule_tuned_with_falls: for each target, T2 is picked from a coarse grid
      to maximise event recall on the validation subjects' falls. This uses
      fall data the autoencoders never see, so it favours the rule.
    rule_adl_only: no fall data, like the autoencoders. For each T2 on a fine
      log grid (0.005 to 1 g, plus no stillness check), T1 is the quantile
      that meets the target. Of those pairs, T2 is the one where the impact
      check alone (window max |a| > T1) and the stillness check alone (some
      sample in the window followed by std < T2) flag the same share of
      validation ADL windows: the false-alarm budget is split evenly between
      the two checks. This criterion was fixed before seeing any results and
      is the like-for-like comparison. Other ADL-only choices of T2 give very
      different recall; results_rule_adl_sensitivity in the JSON records the
      whole family (diagnostic only, never used to choose a threshold).
    rule_impact_only: no stillness check, T1 alone at the ADL target.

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
T2_GRID = [0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, np.inf]        # tuned with falls
T2_GRID_ADL = list(np.geomspace(0.005, 1.0, 81)) + [np.inf]                # tuned on ADLs only

AE_MODELS = ["ae_16_8_4", "ae_32_16_8", "ae_16_8_4_mag"]
RULES = ["rule_tuned_with_falls", "rule_adl_only", "rule_impact_only"]
DETECTORS = ["ae_16_8_4", "ae_32_16_8", "rule_tuned_with_falls", "rule_adl_only", "rule_impact_only",
             "ae_16_8_4_mag"]
FIG_DETECTORS = DETECTORS[:4]
LABELS = {
    "ae_16_8_4": "Autoencoder 16-8-4 (deployed arch.)",
    "ae_32_16_8": "Autoencoder 32-16-8 (sweep best)",
    "rule_tuned_with_falls": "Rule: impact + stillness, tuned with falls",
    "rule_adl_only": "Rule: impact + stillness, tuned on ADLs only",
    "rule_impact_only": "Rule: impact only, tuned on ADLs only",
    "ae_16_8_4_mag": "Autoencoder 16-8-4, |a| and |gyro| only",
}
COLORS = {"ae_16_8_4": "#257de0", "ae_32_16_8": "#f47230", "rule_tuned_with_falls": "#00b894",
          "rule_adl_only": "#7d4fd6", "rule_impact_only": "#8a8a8a", "ae_16_8_4_mag": "#f2a600"}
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


class RuleFeatures:
    """Per-sample |a| and look-ahead std for every trial, concatenated, plus the
    sample indices of every window, so rule scores for any T2 are one gather."""

    def __init__(self, D):
        a0, a1 = RULE_LOOK
        amags, stds, offsets, off = [], [], [], 0
        for t in D.trials:
            amag = t[:, 6].astype(np.float64)
            n = len(amag)
            # rolling std of amag[t+a0 : t+a1] for every t with full look-ahead;
            # samples without it can never count as "followed by stillness"
            sd = np.full(n, np.inf)
            if n > a1:
                seg = np.lib.stride_tricks.sliding_window_view(amag[a0:], a1 - a0)[: n - a1]
                sd[: n - a1] = seg.std(axis=1)
            amags.append(amag)
            stds.append(sd)
            offsets.append(off)
            off += n
        self.amag = np.concatenate(amags)
        self.std = np.concatenate(stds)
        lens = np.array([len(t) for t in D.trials])
        assert np.all(D.w_start + WINDOW <= lens[D.w_trial])
        self.idx = (np.array(offsets)[D.w_trial] + D.w_start)[:, None] + np.arange(WINDOW)
        self.win_max_amag = self.amag[self.idx].max(axis=1)   # impact check alone
        self.win_min_std = self.std[self.idx].min(axis=1)     # stillness check alone
        self._cache = {}

    def scores(self, t2, windows=None):
        """Window score: max over the window of |a|[t] where std after t < T2, else 0."""
        if windows is None and t2 in self._cache:
            return self._cache[t2]
        sample = np.where(self.std < t2, self.amag, 0.0)
        idx = self.idx if windows is None else self.idx[windows]
        out = sample[idx].max(axis=1).astype(np.float32)
        if windows is None:
            self._cache[t2] = out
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


def choose_rule_with_falls(D, R, wv, val_fall, far):
    """T2 from T2_GRID maximising validation-subject fall recall (K = 2); T1 at the ADL target."""
    best = None
    for t2 in T2_GRID:
        s = R.scores(t2)
        thr = threshold_at(s[wv], far)
        rec = fall_summary(D, s, val_fall, thr, 2, RULE_DELAY_S)["recall"]
        if best is None or rec > best[0] + 1e-12:
            best = (rec, t2, thr)
    return best[1], best[2], {}


def choose_rule_adl_only(D, R, wv, val_fall, far):
    """No fall data. For every T2 on a fine grid, T1 is set so the rule flags the
    target share of validation ADL windows. Of those (T1, T2) pairs, keep the one
    where the impact check alone (window max |a| > T1) and the stillness check
    alone (some sample in the window followed by std < T2) flag the same share
    of validation ADL windows, i.e. the false-alarm budget is split evenly.
    val_fall is not used."""
    wv_idx = np.where(wv)[0]
    amax, smin = R.win_max_amag[wv_idx], R.win_min_std[wv_idx]
    best = None
    for t2 in T2_GRID_ADL:
        thr = threshold_at(R.scores(t2, wv_idx), far)
        imp = float((amax > thr).mean())
        still = float((smin < t2).mean())
        gap = abs(np.log(max(imp, 1e-9)) - np.log(max(still, 1e-9)))
        if best is None or gap < best[0] - 1e-12:
            best = (gap, t2, thr, {"val_adl_share_impact_check_alone": imp,
                                   "val_adl_share_stillness_check_alone": still})
    return best[1], best[2], best[3]


def choose_rule_impact_only(D, R, wv, val_fall, far):
    """No fall data and no stillness check: one threshold on window max |a|."""
    return np.inf, threshold_at(R.scores(np.inf)[wv], far), {}


def rule_adl_sensitivity(D, R):
    """Diagnostic only, never used to choose anything: for every T2 on the ADL-only
    grid, set T1 at each target on validation ADLs and record held-out results.
    Shows how much the ADL-only rule depends on the T2 tie-break."""
    out = {f"{int(far * 100)}pct": {"T1_g": [], "recall": [], "false_alarms_per_hour": []} for far in TARGETS}
    for sp in D.splits:
        wv = windows_of_trials(D, np.where(D.trial_mask(sp["val"], False))[0])
        tf = np.where(D.trial_mask(sp["test"], True))[0]
        ta = np.where(D.trial_mask(sp["test"], False))[0]
        for far in TARGETS:
            o = out[f"{int(far * 100)}pct"]
            rows = []
            for t2 in T2_GRID_ADL:
                s = R.scores(t2)
                thr = threshold_at(s[wv], far)
                rows.append((thr, fall_summary(D, s, tf, thr, 2, RULE_DELAY_S)["recall"],
                             adl_summary(D, s, ta, thr, 2, RULE_DELAY_S)["false_alarms_per_hour"]))
            rows = np.array(rows)
            o["T1_g"].append(rows[:, 0]); o["recall"].append(rows[:, 1]); o["false_alarms_per_hour"].append(rows[:, 2])
    res = {"note": "Diagnostic, uses held-out test subjects; not used to choose any threshold. "
                   "Every row meets the target on validation ADL windows. K = 2.",
           "T2_g": [None if np.isinf(t) else float(t) for t in T2_GRID_ADL]}
    for t, o in out.items():
        rec = np.array(o["recall"])
        res[t] = {"T1_g_mean": np.array(o["T1_g"]).mean(0).tolist(),
                  "test_fall_recall_mean": rec.mean(0).tolist(),
                  "test_fall_recall_min_over_splits": rec.min(0).tolist(),
                  "test_fall_recall_max_over_splits": rec.max(0).tolist(),
                  "test_adl_false_alarms_per_hour_mean": np.array(o["false_alarms_per_hour"]).mean(0).tolist(),
                  "range_of_mean_recall": [float(rec.mean(0).min()), float(rec.mean(0).max())]}
    return res


def evaluate_split(D, k_split, R):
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
        if det in RULES:
            # one (T1, T2) per target; AUC uses the 5 % choice
            choose = {"rule_tuned_with_falls": choose_rule_with_falls,
                      "rule_adl_only": choose_rule_adl_only,
                      "rule_impact_only": choose_rule_impact_only}[det]
            per_target = {far: choose(D, R, wv, tr["val_fall"], far) for far in TARGETS}
            delay = RULE_DELAY_S
        else:
            s_ae = D.scores[f"split{k_split}_{det}"]
            delay = 0.0

        for far in TARGETS:
            if det in RULES:
                t2, thr, info = per_target[far]
                s = R.scores(t2)
            else:
                s, t2, info = s_ae, None, {}
                thr = threshold_at(s[wv], far)
            r = {
                "threshold": thr,
                "val_adl_window_far_achieved": float((s[wv] > thr).mean()),
                "test_adl_window_far": float((s[wt_neg] > thr).mean()),
                "test_impact_window_recall": float((s[wt_pos] > thr).mean()),
            }
            if t2 is not None:
                r["rule_impact_T1_g"] = thr
                r["rule_stillness_std_T2_g"] = None if np.isinf(t2) else t2
                r.update(info)
            for k in KS:
                r[f"k{k}"] = {
                    "test_falls": fall_summary(D, s, tr["test_fall"], thr, k, delay),
                    "test_adl": adl_summary(D, s, tr["test_adl"], thr, k, delay),
                    "elderly_adl": adl_summary(D, s, tr["se_adl"], thr, k, delay),
                    "se06_falls": fall_summary(D, s, tr["se06_fall"], thr, k, delay),
                }
            res["targets"][f"{int(far * 100)}pct"] = r

        s_auc = R.scores(per_target[0.05][0]) if det in RULES else s_ae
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


def fig_roc(per_split, agg, path, style=None):
    grid = np.logspace(-3, 0, 400)
    dets = FIG_DETECTORS if style is None else style["dets"]
    fig, ax = plt.subplots(figsize=(8, 7.2) if style is None else (16, 9),
                           dpi=150 if style is None else 100)
    styles = ["-", "--", ":", "-."]
    for j, det in enumerate(dets):
        tpr = mean_roc([p[det]["_roc"] for p in per_split], grid)
        auc = agg[det]["roc_auc"]["mean"]
        color = COLORS[det] if style is None else style["colors"][j]
        ax.plot(grid, tpr, color=color, linewidth=2 if style is None else 3.5,
                linestyle=styles[j],
                label=f"{LABELS[det]}  (AUC {auc:.3f})" if style is None else style["labels"][det])
    ref = "#9c9c9c" if style is None else style["muted"]
    ax.plot(grid, grid, color=ref, linewidth=1, linestyle=(0, (2, 3)))
    for far in TARGETS:
        ax.axvline(far, color=ref, linewidth=1, alpha=0.6)
        ax.text(far, 1.02, f"{far:.0%} FAR", color=ref, ha="center", va="bottom",
                fontsize=9 if style is None else 13)
    ax.set_xscale("log")
    ax.set_xlabel("False-alarm rate on ADL windows (log scale)")
    ax.set_ylabel("Share of impact windows detected")
    ax.set_title("SisFall, held-out subjects: window-level ROC (mean of 5 splits)", pad=22)
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(0, 1.01)
    if style is None:
        style_standard(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, ncol=2, fontsize=8)
    else:
        apply_dark_style(fig, ax, style)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def fig_per_type(agg, path, target="5pct", style=None):
    dets = FIG_DETECTORS if style is None else style["dets"]
    x = np.arange(len(FALL_CODES))
    width = 0.8 / len(dets)
    fig, ax = plt.subplots(figsize=(12, 5) if style is None else (16, 8),
                           dpi=150 if style is None else 100)
    hatches = ["", "//", "..", "xx"]
    for j, det in enumerate(dets):
        pt = agg[det]["targets"][target]["k2"]["test_falls"]["per_type"]
        m = np.array([pt[c]["mean"] for c in FALL_CODES])
        sd = np.array([pt[c]["std"] for c in FALL_CODES])
        color = COLORS[det] if style is None else style["colors"][j]
        edge = "white" if style is None else style["bg"]
        yerr = np.vstack([np.minimum(sd, m), np.minimum(sd, 1 - m)])
        ax.bar(x + (j - (len(dets) - 1) / 2) * width, m, width * 0.92, yerr=yerr,
               color=color, edgecolor=edge, linewidth=0, hatch=hatches[j],
               error_kw={"elinewidth": 1, "ecolor": "#666666" if style is None else style["muted"]},
               label=LABELS[det] if style is None else style["labels"][det])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{loader.FALL_NAMES[c]}" for c in FALL_CODES],
                       rotation=60, ha="right", fontsize=8 if style is None else 11)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Fall trials detected (2-window rule)")
    ax.set_title(f"SisFall recall per fall type at {target.replace('pct', '%')} ADL false-alarm rate "
                 "(held-out subjects, mean and std of 5 splits)")
    if style is None:
        style_standard(ax)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2)
    else:
        apply_dark_style(fig, ax, style)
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


DARK_STYLE = {
    "bg": "#133524", "text": "#DCE6E0", "muted": "#9DB8AC",
    "colors": ["#D6BE8A", "#E3A497", "#9DB8AC"],
}


def apply_dark_style(fig, ax, p):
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
    print("Computing rule features ...", flush=True)
    R = RuleFeatures(D)
    per_split = []
    for k in range(len(D.splits)):
        per_split.append(evaluate_split(D, k, R))
        print(f"split {k} done: " + ", ".join(
            f"{d} AUC {per_split[-1][d]['roc_auc']:.3f} rec@5% "
            f"{per_split[-1][d]['targets']['5pct']['k2']['test_falls']['recall']:.3f}" for d in DETECTORS), flush=True)
    agg = aggregate(per_split)

    chosen = {r: {t: {"T1_g": [p[r]["targets"][t]["rule_impact_T1_g"] for p in per_split],
                      "T2_g": [p[r]["targets"][t]["rule_stillness_std_T2_g"] for p in per_split]}
                  for t in ("1pct", "5pct")} for r in RULES}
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
                     "rule_tuned_with_falls": {
                         "T2_grid_g": [None if np.isinf(t) else t for t in T2_GRID],
                         "chosen_per_split": chosen["rule_tuned_with_falls"],
                         "note": "T1 set by the validation ADL FAR target; T2 chosen to maximise validation-subject fall recall."},
                     "rule_adl_only": {
                         "T2_grid_g": {"geomspace": [0.005, 1.0, 81], "plus": "no stillness check (inf)"},
                         "chosen_per_split": chosen["rule_adl_only"],
                         "note": "No fall data. For each T2, T1 is set by the validation ADL FAR target; "
                                 "T2 is the one where the impact check alone and the stillness check alone "
                                 "flag the same share of validation ADL windows."},
                     "rule_impact_only": {"note": "No fall data, no stillness check: T1 on window max |a| set by the validation ADL FAR target."},
                     "note": "The autoencoders use no fall data; rule_adl_only (criterion fixed before results) is the "
                             "like-for-like comparison. See results_rule_adl_sensitivity for how much it depends on T2."},
        },
        "training": D.train_meta,
        "detectors": {d: LABELS[d] for d in DETECTORS},
        "results": agg,
        "results_rule_adl_sensitivity": rule_adl_sensitivity(D, R),
        "per_split": [{d: {kk: vv for kk, vv in p[d].items() if not kk.startswith("_")} for d in DETECTORS}
                      for p in per_split],
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(round_floats(out), indent=1) + "\n")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_roc(per_split, agg, FIG_DIR / "sisfall_roc.png")
    fig_per_type(agg, FIG_DIR / "sisfall_recall_per_fall_type.png")
    fig_scores(per_split, agg, FIG_DIR / "sisfall_ae_score_distribution.png")
    dark = dict(DARK_STYLE, dets=["ae_16_8_4", "rule_impact_only"], legend_loc="lower right",
              labels={"ae_16_8_4": "Autoencoder", "rule_impact_only": "Impact rule"})
    fig_roc(per_split, agg, FIG_DIR / "sisfall_roc_dark.png", style=dark)
    fig_per_type(agg, FIG_DIR / "sisfall_recall_per_fall_type_dark.png",
                 style=dict(dark, legend_loc="above"))
    print(f"Wrote {RESULTS} and figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
