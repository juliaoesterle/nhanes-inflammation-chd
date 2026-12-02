"""
Collect the results of the team analysis and plot them side by side.

Sources (read only, nothing is re-fitted here):
  newagy/results/tables/*.csv, newagy/results/cv/*.csv  (incl. step 08: L1 selection, l1sel_*.csv)
      the shared pipeline (Marco): cohort, preprocessing (median + missing indicator inside the
      folds), repeated nested CV (5 x 3 outer folds, 5 inner) for six algorithms, association
      analysis, design experiments E1-E4, sensitivity analyses
  notebooks/Peti/results/tables/*.csv and outputs saved in notebooks/Peti/01_lasso_ridge.ipynb
      Lasso / Ridge and L1 feature selection on the S3 pool (Petya), evaluated on the fixed
      80/20 split of prepare_data.py

Order: run `python newagy/run_all.py` and Petya's notebook first, then from the repo root
    python comparison/compare_models.py
If an expected table or notebook output is missing, the script stops with an error instead of
plotting old numbers.

Outputs in comparison/:
  performance_nested_cv.csv   mean of the 15 outer folds, one row per algorithm x feature set
  marker_gain.csv             AUC gain M3 - M2 per model (nested CV and Petya's fixed split)
  odds_ratios.csv             adjusted odds ratios of NLR and hs-CRP (models + sensitivity)
  figures/all_six_models/*.png, *.pdf     every figure with all six algorithms
  figures/best_four_models/*.png, *.pdf   the same figures with the four algorithms with the highest
                                          mean ROC-AUC on M3 (the set we report)
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
TAB = ROOT / "newagy" / "results" / "tables"
CV = ROOT / "newagy" / "results" / "cv"
PETI = ROOT / "notebooks" / "Peti"

FEATURE_SETS = ["M2", "M2+NLR", "M2+CRP", "M3"]   # all six algorithms
LR_LADDER = ["M4-CRP", "M4-NLR", "M4", "M0", "M1", "M2", "M3"]   # logistic regression only
# fixed order = fixed colour (validated categorical palette); identity is also carried by marker + label
ALGOS = {
    "LR": {"name": "Logistic regression", "color": "#2a78d6", "marker": "o"},
    "EN": {"name": "Elastic net", "color": "#eb6834", "marker": "s"},
    "DT": {"name": "Decision tree", "color": "#1baf7a", "marker": "^"},
    "kNN": {"name": "k-NN", "color": "#eda100", "marker": "D"},
    "SVM": {"name": "SVM (RBF)", "color": "#e87ba4", "marker": "v"},
    "RF": {"name": "Random forest", "color": "#008300", "marker": "P"},
}
PETI_COLOR = "#6250d6"


def read(path):
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(ROOT)} is missing: run the pipeline first")
    return pd.read_csv(path)


# =====================================================================
# 1. Collect
# =====================================================================
perf = read(TAB / "main_performance.csv")
folds = read(CV / "fold_metrics.csv")
gain = read(TAB / "main_marker_gain.csv")
vs_lr = read(TAB / "main_algorithm_vs_lr.csv")
odds = read(TAB / "assoc_odds_ratios.csv")
sens = read(TAB / "sensitivity_association.csv")
e1 = read(TAB / "e1_missing_data_summary.csv")
e2 = read(TAB / "e2_feature_selection_summary.csv")
e3 = read(TAB / "e3_imbalance_summary.csv")
e4 = read(TAB / "e4_split_variability.csv")
ranks = read(TAB / "permutation_importance_ranks.csv").set_index("Unnamed: 0")
l1perf = read(TAB / "l1sel_performance.csv")
l1comp = read(TAB / "l1sel_comparisons.csv")
l1freq = read(TAB / "l1sel_selection_frequency.csv").set_index("variable")

# 95% interval of the fold AUCs (t, Nadeau-Bengio corrected, like the marker gain)
from scipy import stats  # noqa: E402

J = folds.groupby(["algo", "fs"]).size().iloc[0]
q = stats.t.ppf(0.975, J - 1) * np.sqrt(1 / J + 1 / 4)
perf = perf.assign(auc_lo=perf.auc - q * perf.auc_sd, auc_hi=perf.auc + q * perf.auc_sd)
summary = perf[
    ["algo", "fs", "auc", "auc_lo", "auc_hi", "pr_auc", "brier", "scaled_brier", "cal_slope", "overfit_gap"]]
summary.to_csv(OUT / "performance_nested_cv.csv", index=False)

# Petya: fixed 80/20 split, bootstrap CI of the test-set dAUC (saved only as notebook output)
nb = json.loads((PETI / "01_lasso_ridge.ipynb").read_text(encoding="utf-8"))
texts = ["".join(o.get("text") or o.get("data", {}).get("text/plain", ""))
         for c in nb["cells"] for o in c.get("outputs", [])]
peti_gain = []
for t in texts:
    for m in re.finditer(r"(Lasso|Ridge)\s+Change in ROC-AUC \(M3 - M2\): (-?[\d.]+)\s+95% bootstrap CI: "
                         r"\((-?[\d.]+), (-?[\d.]+)\)", t):
        peti_gain.append({"model": m[1], "design": "fixed 80/20 split, bootstrap CI",
                          "delta_auc": float(m[2]), "lo": float(m[3]), "hi": float(m[4])})
if sorted(g["model"] for g in peti_gain) != ["Lasso", "Ridge"]:
    raise ValueError("Petya's bootstrap dAUC output not found in the notebook")
peti_s3 = [m.groups() for t in texts if "L1 selection" in t
           for m in re.finditer(r"^\s*\d+\s+(L1 selection(?: \(median\))? \+ L[12] classifier)"
                                r"\s+(?:L1-selected S3\s+)?([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", t, re.M)]
peti_test = read(PETI / "results" / "tables" / "model_comparison.csv")
peti_cv = read(PETI / "results" / "tables" / "cross_validation_results.csv")

marker_gain = pd.concat([
    gain.assign(model=gain.algo.map(lambda a: ALGOS[a]["name"]), design="nested CV (15 outer folds)")
        [["model", "design", "auc_M2", "auc_M3", "delta_auc", "lo", "hi", "p_bonferroni"]],
    pd.DataFrame(peti_gain).merge(
        peti_test.pivot(index="Model", columns="Feature set", values="ROC-AUC")[["M2", "M3"]]
        .rename(columns={"M2": "auc_M2", "M3": "auc_M3"}), left_on="model", right_index=True),
], ignore_index=True)
marker_gain.to_csv(OUT / "marker_gain.csv", index=False)

or_rows = odds[~odds.adjusted_for_other_marker & (odds.analysis == "Median + indicator (primary)")]
or_rows = or_rows[["marker", "model", "n", "or", "lo", "hi", "p"]].rename(columns={"model": "analysis"})
sens_long = []
for _, r in sens.iterrows():
    for mk in ("NLR", "hs-CRP"):
        sens_long.append({"marker": mk, "analysis": r.analysis, "n": r.n, "or": r[f"{mk}_or"],
                          "lo": r[f"{mk}_lo"], "hi": r[f"{mk}_hi"], "p": r[f"{mk}_p"]})
ors = pd.concat([or_rows[or_rows.analysis == "Model 1"], pd.DataFrame(sens_long)], ignore_index=True)
ors.to_csv(OUT / "odds_ratios.csv", index=False)

pd.set_option("display.width", 160)
print(summary[summary.fs == "M3"].round(4).to_string(index=False))
print("\n" + marker_gain.round(4).to_string(index=False))
print("\n" + ors.round(3).to_string(index=False))
print("\nPetya, L1 selection on S3 (fixed test split):", peti_s3)

# =====================================================================
# 2. Plot
# =====================================================================
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 9.5, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 8.5, "ytick.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "legend.fontsize": 8.5, "lines.linewidth": 2, "font.size": 9.5,
})
DOT = dict(ms=7, capsize=0, elinewidth=2, markeredgecolor=SURFACE, markeredgewidth=1.5)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def spread(values, min_gap):
    """Nudge label positions apart so they do not overlap (keeps the order)."""
    order = np.argsort(values)
    pos = np.array(values, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (pos - np.array(values)[order]).mean()
    out = np.empty_like(pos)
    out[order] = pos - shift
    return out


def fmt_ci(v, lo, hi, d=3, sign=True):
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{f.format(v)} ({f.format(lo)} to {f.format(hi)})".replace("-", "−")


ALL_ALGOS = dict(ALGOS)
m3_auc = perf[perf.fs == "M3"].set_index("algo")["auc"]
BEST_FOUR = [a for a in ALL_ALGOS if a in m3_auc.nlargest(4).index]


def make_figures(algos, folder):
    """All figures for the algorithms in `algos` (colours stay fixed per algorithm)."""
    global FIG_DIR
    FIG_DIR = FIG / folder
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ALGOS = {a: ALL_ALGOS[a] for a in algos}

    # --- Figure 1: association (H1a, H1b) ----------------------------------
    labels = {"Model 1": "Model 1: age, sex",
              "Primary (Model 2, median + indicator)": "Model 2: + risk factors (primary)",
              "Model 3 (+ lipid-lowering drugs)": "Model 3: + lipid-lowering medication",
              "Complete cases (listwise deletion)": "Complete cases",
              "Exclude hs-CRP > 10 mg/L": "hs-CRP > 10 mg/L excluded",
              "Survey-weighted (US population)": "Survey-weighted",
              "Outcome incl. angina": "Outcome incl. angina"}
    order = list(labels)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, mk in zip(axes, ["NLR", "hs-CRP"]):
        sub = ors[ors.marker == mk].set_index("analysis").loc[order].reset_index()
        y = np.arange(len(sub)) + np.where(np.arange(len(sub)) >= 3, 0.5, 0)
        ax.axvline(1, color=MUTED, lw=1, ls="--")
        ax.axhspan(0.6, 1.4, color=GRID, alpha=0.5, lw=0)          # primary model
        ax.errorbar(sub["or"], y, xerr=[sub["or"] - sub.lo, sub.hi - sub["or"]], fmt="o",
                    color=ALGOS["LR"]["color"], ecolor=ALGOS["LR"]["color"], **DOT)
        for yi, (_, r) in zip(y, sub.iterrows()):
            ax.text(1.62, yi, f"{r['or']:.2f} ({r.lo:.2f}–{r.hi:.2f})  p = {r.p:.3f}".replace("p = 0.000", "p < 0.001"),
                    va="center", fontsize=8.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xlim(0.75, 1.6)
        ax.set_xticks([0.8, 1, 1.2, 1.4], ["0.8", "1", "1.2", "1.4"])
        ax.minorticks_off()
        ax.grid(axis="y", visible=False)
        ax.set_title(f"log {mk}, per 1 SD", loc="left")
        ax.set_xlabel("Odds ratio for CHD/MI (95% CI)")
        ax.text(0.01, 2.95, "sensitivity analyses (each changes one choice of Model 2)", fontsize=8, color=MUTED,
                transform=ax.get_yaxis_transform(), va="center",
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
    axes[0].set_yticks(y, [labels[a] for a in order])
    axes[0].invert_yaxis()
    fig.text(0.01, -0.03, "Logistic regression, n = 5,538 (412 cases); each marker in its own model. "
             "Shaded row = primary analysis. Bonferroni threshold for the two markers: p < 0.025.",
             fontsize=8, color=INK2)
    fig.subplots_adjust(wspace=0.85)
    save(fig, "1_association_odds_ratios")

    # --- Figure 2: marker gain (H1c) ----------------------------------------
    names = [m["name"] for m in ALGOS.values()]
    mg = marker_gain[marker_gain.model.isin(names) | marker_gain.design.str.startswith("fixed")].reset_index(drop=True)
    n_cv = len(names)
    fig, ax = plt.subplots(figsize=(8.2, 1.9 + 0.33 * len(mg)))
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.axvline(0.01, color=AXIS, lw=1, ls=":")
    ax.text(0.0102, -0.8, "relevant gain (ΔAUC ≥ 0.01)", color=MUTED, fontsize=7.5, va="center")
    ys = []
    for i, r in mg.iterrows():
        yi = i + (0.7 if r.design.startswith("fixed") else 0)
        ys.append(yi)
        key = next((k for k, v in ALGOS.items() if v["name"] == r.model), None)
        color, marker = (ALGOS[key]["color"], ALGOS[key]["marker"]) if key else (PETI_COLOR, "X")
        ax.errorbar(r.delta_auc, yi, xerr=[[r.delta_auc - r.lo], [r.hi - r.delta_auc]], fmt=marker,
                    color=color, ecolor=color, **DOT)
        ax.text(0.0215, yi, fmt_ci(r.delta_auc, r.lo, r.hi, 4), va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(ys, [r.model + (" (Petya)" if r.design.startswith("fixed") else "") for _, r in mg.iterrows()])
    ax.set_xlim(-0.015, 0.021)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in ROC-AUC when adding log NLR + log hs-CRP to M2 (95% CI)")
    ax.set_title("Do the markers improve discrimination? M3 vs. M2", loc="left")
    ax.text(-0.0148, n_cv - 0.15, "fixed 80/20 test split, bootstrap CI", fontsize=8, color=MUTED)
    ax.text(-0.0148, -0.8, "nested CV, 15 outer folds, corrected t CI", fontsize=8, color=MUTED)
    ax.set_ylim(len(mg) + 0.2, -1.2)
    save(fig, "2_marker_gain_delta_auc")

    # --- Figure 3: performance across feature sets -------------------------
    panels = [("auc", "ROC-AUC", "higher is better", 0.0045, "{:.3f}"),
              ("pr_auc", "PR-AUC", "higher is better · random = 0.074", 0.009, "{:.3f}"),
              ("brier", "Brier score", "lower is better · always 7.4% = 0.069", 0.0006, "{:.4f}")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    x = np.arange(len(FEATURE_SETS))
    for ax, (col, title, note, gap, fmt) in zip(axes, panels):
        ends = []
        for a, m in ALGOS.items():
            s = perf[perf.algo == a].set_index("fs").loc[FEATURE_SETS]
            ax.plot(x, s[col], color=m["color"], lw=2, zorder=2)
            ax.plot(x, s[col], m["marker"], color=m["color"], ms=7, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)
            ends.append((m["name"], s[col].iloc[-1]))
        for (name, v), yl in zip(ends, spread([v for _, v in ends], gap)):
            ax.plot([3.06, 3.22], [v, yl], color=AXIS, lw=0.8)
            ax.text(3.27, yl, f"{name} " + fmt.format(v), va="center", fontsize=8.5, color=INK2)
        ax.set_xticks(x, FEATURE_SETS)
        ax.set_xlim(-0.25, 3.25)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", pad=18)
        ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
        ax.set_xlabel("Feature set")
    axes[0].legend(handles=[plt.Line2D([], [], color=m["color"], marker=m["marker"], lw=2, label=m["name"])
                            for m in ALGOS.values()], loc="center left", bbox_to_anchor=(0.02, 0.5), fontsize=8)
    fig.text(0.01, -0.06, "Mean over 15 outer test folds of the repeated nested CV (n = 5,538, 412 cases). "
             "M2 = age, sex, race/ethnicity, income, BMI, smoking, diabetes, hypertension, total and HDL cholesterol, "
             "eGFR · M3 = M2 + log NLR + log hs-CRP.\nThe SVM uses balanced class "
             "weights with Platt scaling; all other models are fitted at the natural prevalence (decision E3).",
             fontsize=8, color=INK2)
    fig.subplots_adjust(wspace=0.85)
    save(fig, "3_performance_by_feature_set")

    # --- Figure 3b: logistic regression from markers alone to the full model --
    lad = perf[perf.algo == "LR"].set_index("fs").loc[LR_LADDER].reset_index()
    lad_lab = {"M4-CRP": "log hs-CRP alone", "M4-NLR": "log NLR alone", "M4": "both markers alone",
               "M0": "M0: age, sex", "M1": "M1: + race/ethnicity, income, BMI",
               "M2": "M2: + established risk factors", "M3": "M3: M2 + both markers"}
    fig, ax = plt.subplots(figsize=(7.8, 3.3))
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(0.503, 2.7, "chance", color=MUTED, fontsize=8, va="center")
    yy = np.arange(len(lad)) + np.where(np.arange(len(lad)) >= 3, 0.4, 0)
    ax.errorbar(lad.auc, yy, xerr=[lad.auc - lad.auc_lo, lad.auc_hi - lad.auc], fmt="o",
                color=ALGOS["LR"]["color"], ecolor=ALGOS["LR"]["color"], **DOT)
    for yi, (_, r) in zip(yy, lad.iterrows()):
        ax.text(0.915, yi, fmt_ci(r.auc, r.auc_lo, r.auc_hi, 3, sign=False), va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(yy, [lad_lab[f] for f in lad.fs])
    ax.invert_yaxis()
    ax.set_xlim(0.45, 0.91)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ROC-AUC, logistic regression (mean of 15 outer folds, 95% CI)")
    ax.set_title("How much do the markers and the risk factors discriminate?", loc="left")
    save(fig, "3b_logistic_regression_feature_sets")

    # --- Figure 4: algorithms vs. logistic regression ------------------------
    v = vs_lr.assign(algo=vs_lr.comparison.str.split(" ").str[0])
    v = v[v.algo.isin(ALGOS)].reset_index(drop=True)
    lr_auc = perf.set_index(["algo", "fs"]).loc[("LR", "M3"), "auc"]
    fig, ax = plt.subplots(figsize=(8.2, 1.4 + 0.3 * len(v)))
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    for i, r in v.iterrows():
        m = ALGOS[r.algo]
        ax.errorbar(r.delta_auc, i, xerr=[[r.delta_auc - r.lo], [r.hi - r.delta_auc]], fmt=m["marker"],
                    color=m["color"], ecolor=m["color"], **DOT)
        p = "< 0.001" if r.p_bonferroni < 0.001 else (f"= {r.p_bonferroni:.3f}" if r.p_bonferroni < 0.01 else f"= {r.p_bonferroni:.2f}")
        ax.text(0.024, i, f"{fmt_ci(r.delta_auc, r.lo, r.hi, 4)}  p_Bonf {p}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(v)), [ALGOS[a]["name"] for a in v.algo])
    ax.invert_yaxis()
    ax.set_xlim(min(-0.02, v.lo.min() * 1.15), 0.022)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"ROC-AUC minus logistic regression (LR = {lr_auc:.3f}), feature set M3 (95% CI)")
    ax.set_title("Is any algorithm better than logistic regression?", loc="left")
    if len(v) < 5:
        fig.text(0.01, -0.6 / fig.get_figheight(), "p_Bonf: Bonferroni over all five comparisons with "
                 "logistic regression.", fontsize=8, color=INK2, va="top")
    save(fig, "4_algorithms_vs_logistic_regression")

    # --- Figure 5: design experiments E1-E4 ---------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    ax = axes[0]
    lab1 = {"complete_case": "Listwise deletion", "drop_income": "Drop income", "median": "Median + indicator"}
    for j, (learner, g) in enumerate(e1.groupby("learner", sort=False)):
        m = ALL_ALGOS[learner]
        yy = np.arange(len(g)) + (j - 0.5) * 0.24
        ax.plot(g.auc_common, yy, m["marker"], color=m["color"], ms=7, markeredgecolor=SURFACE, label=m["name"])
    ax.set_yticks(range(3), [lab1[s] for s in e1.strategy.unique()])
    ax.set_xlabel("ROC-AUC on the same complete-case test people")
    ax.set_title("E1  Missing data", loc="left")
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_xlim(0.85, 0.875)

    ax = axes[1]
    lab2 = [s.split(" ")[0] + " " + {"S1": "literature set", "S2": "lasso, all columns",
                                      "S3": "lasso, screened pool"}[s.split(" ")[0]] for s in e2.strategy]
    ax.errorbar(e2.auc_mean, range(len(e2)), xerr=[e2.auc_mean - e2.auc_lo, e2.auc_hi - e2.auc_mean], fmt="o",
                color=ALGOS["LR"]["color"], ecolor=ALGOS["LR"]["color"], **DOT)
    for i, r in e2.iterrows():
        note = f"{r.n_selected_mean:.0f} variables" + (f"\n{r.share_leakage_in_top20:.0%} of top 20 are leakage"
                                                        if pd.notna(r.share_leakage_in_top20) else "")
        ax.text(r.auc_mean, i + 0.12, note, va="top", ha="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(e2)), lab2)
    ax.set_ylim(len(e2) - 0.4, -0.4)
    ax.set_xlim(0.84, 0.99)
    ax.set_xlabel("ROC-AUC (10 outer folds, 95% CI)")
    ax.set_title("E2  Feature selection", loc="left")

    ax = axes[2]
    opts = ["none", "class_weight", "oversample", "undersample", "smote"]
    for j, (learner, g) in enumerate(e3.groupby("learner", sort=False)):
        m = ALL_ALGOS[learner]
        g = g.set_index("option").loc[opts]
        yy = np.arange(len(opts)) + (j - 0.5) * 0.24
        ax.plot(g.brier, yy, m["marker"], color=m["color"], ms=7, markeredgecolor=SURFACE, label=m["name"])
    ax.set_yticks(range(len(opts)), ["None", "Class weights", "Oversampling", "Undersampling", "SMOTE"])
    ax.set_xlabel("Brier score (lower is better)")
    ax.set_xticks([0.06, 0.10, 0.14])
    ax.set_title("E3  Class imbalance", loc="left")
    ax.legend(loc="upper right", fontsize=7.5)

    ax = axes[3]
    ax.hist(e4.auc_M3, bins=25, color=ALGOS["LR"]["color"], edgecolor=SURFACE, linewidth=1)
    lo, hi = e4.auc_M3.quantile([0.025, 0.975])
    ax.axvline(e4.auc_M3.mean(), color=INK2, lw=1)
    ax.text(0.03, 0.95, f"range {e4.auc_M3.min():.3f}–{e4.auc_M3.max():.3f}\nmiddle 95%: {lo:.3f}–{hi:.3f}\n"
            f"ΔAUC < 0 in {(e4.delta_auc < 0).mean():.0%} of splits", transform=ax.transAxes,
            va="top", fontsize=7.5, color=INK2, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2))
    ax.set_xlabel("Test ROC-AUC of LR M3, 200 random 80/20 splits")
    ax.set_ylabel("Splits")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.set_title("E4  One split is not enough", loc="left")
    for ax in (axes[0], axes[2]):
        ax.invert_yaxis()
    for ax in axes[:3]:
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.75)
    save(fig, "5_design_experiments")

    # --- Figure 6: permutation importance ranks ------------------------------
    r = ranks[list(ALGOS)].loc[ranks[list(ALGOS)].mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#104281", "#3987e5", "#cde2fb"])
    ax.imshow(r.to_numpy(), cmap=cmap, vmin=1, vmax=len(r), aspect="auto")
    for (i, j), val in np.ndenumerate(r.to_numpy()):
        ax.text(j, i, int(val), ha="center", va="center", fontsize=8.5,
                color=SURFACE if val <= len(r) / 2 else INK)
    ax.set_xticks(range(len(ALGOS)), [ALGOS[a]["name"].replace(" ", "\n", 1) for a in r.columns], fontsize=8)
    ax.set_yticks(range(len(r)), r.index)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() in ("log_nlr", "log_crp"):
            lbl.set_fontweight("bold")
            lbl.set_color(INK)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Permutation importance rank, M3 (1 = most important)", loc="left")
    save(fig, "6_permutation_importance_ranks")

    # --- Figure 7: L1 feature selection for all six algorithms ---------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 1.3 + 0.33 * len(ALGOS)), sharey=True)
    panels = [("S3sel vs M3", "L1-selected pool minus literature set M3",
               "Does a data-driven selection beat the literature set?"),
              ("marker gain within S3sel", "Pool with markers minus pool without markers",
               "Do the markers add anything beyond the selected variables?")]
    for ax, (comp_name, xlabel, title) in zip(axes, panels):
        c = l1comp[l1comp.comparison == comp_name].set_index("algo").loc[list(ALGOS)].reset_index()
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        for i, r in c.iterrows():
            m = ALGOS[r.algo]
            ax.errorbar(r.delta_auc, i, xerr=[[r.delta_auc - r.lo], [r.hi - r.delta_auc]], fmt=m["marker"],
                        color=m["color"], ecolor=m["color"], **DOT)
            ax.text(1.02, i, f"{fmt_ci(r.delta_auc, r.lo, r.hi, 4)}  p_Bonf = {r.p_bonferroni:.2f}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)
        lim = max(0.02, c[["lo", "hi"]].abs().max().max() * 1.1)
        ax.set_xlim(-lim, lim)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"ΔROC-AUC: {xlabel} (95% CI)")
        ax.set_title(title, loc="left")
    axes[0].set_yticks(range(len(ALGOS)), [m["name"] for m in ALGOS.values()])
    axes[0].invert_yaxis()
    fig.text(0.01, -0.6 / fig.get_figheight(), "Repeated nested CV, the same 15 outer folds as Figures 2-4. The L1 selection (SelectFromModel on an "
             "L1 logistic regression, C tuned in the inner CV) runs before each classifier on the 39-variable S3 pool.\n"
             "p_Bonf: Bonferroni over all six algorithms per comparison.",
             fontsize=8, color=INK2, va="top")
    fig.subplots_adjust(wspace=1.0)
    save(fig, "7_l1_selection_all_models")

    # --- Figure 8: how often does each variable survive the L1 selection? ----
    f = l1freq[list(ALGOS)]
    fig, ax = plt.subplots(figsize=(6.4, 8.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#86b6ef", "#104281"])
    ax.imshow(f.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), val in np.ndenumerate(f.to_numpy()):
        ax.text(j, i, f"{val:.0%}" if val < 1 else "all", ha="center", va="center", fontsize=7.5,
                color=SURFACE if val > 0.6 else INK)
    ax.set_xticks(range(len(ALGOS)), [m["name"].replace(" ", "\n", 1) for m in ALGOS.values()], fontsize=8)
    ax.set_yticks(range(len(f)), f.index, fontsize=8)
    for lbl in ax.get_yticklabels():
        if lbl.get_text() in ("log_nlr", "log_crp"):
            lbl.set_fontweight("bold")
            lbl.set_color(INK)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Share of the 15 outer folds in which the\nL1 selection kept the variable", loc="left")
    save(fig, "8_l1_selection_frequency")

make_figures(list(ALL_ALGOS), "all_six_models")
make_figures(BEST_FOUR, "best_four_models")
print("\nBest four by mean M3 ROC-AUC:", ", ".join(f"{a} {m3_auc[a]:.4f}" for a in BEST_FOUR))
print("Figures written to", FIG.relative_to(ROOT), "(all_six_models/, best_four_models/)")
