"""
Presentation / report figures for the four models of the report (logistic regression, random forest, k-NN, SVM).

Style follows a classic ML report: correlation heatmap, grouped bar charts with error bars,
ROC and precision-recall curves per outer fold, confusion matrices, calibration curves, SHAP
beeswarm plots and a t-SNE map of the k-NN feature space. No titles or footnotes inside the
figures (they go on the slide / in the caption); panels are labelled (a)-(d).

Numbers come from the repeated nested CV of newagy/ (same 15 outer folds, same tuning). The
test-fold predictions for the ROC/PR/calibration curves are recomputed here with the identical
nested procedure and cached in newagy/data/ (participant-level, not pushed); their AUCs are
checked against newagy/results/cv/fold_metrics.csv.

    python comparison/presentation_figures.py          # ~5 min the first time, then ~2 min
Output: comparison/presentation_figures/*.png and *.pdf
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.manifold import TSNE
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "newagy"), str(ROOT / "newagy" / "modules")]
import config as cfg  # noqa: E402
from evaluation import outer_folds  # noqa: E402
from models import fit_tuned  # noqa: E402
from pipeline_factory import make_pipeline, make_preprocessor  # noqa: E402

TAB, CVDIR = ROOT / "newagy" / "results" / "tables", ROOT / "newagy" / "results" / "cv"
CACHE = ROOT / "newagy" / "data" / "test_predictions_report_models.parquet"
OUT = Path(__file__).resolve().parent / "presentation_figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- palette (validated: lightness, chroma, colour-blind separation; no orange) -------------
MODELS = {
    "LR": {"name": "Logistic regression", "color": "#2a78d6"},
    "RF": {"name": "Random forest", "color": "#1baf7a"},
    "kNN": {"name": "k-NN", "color": "#6250d6"},
    "SVM": {"name": "SVM", "color": "#e87ba4"},
}
CASE, CONTROL = "#d03b3b", "#86b6ef"            # CHD/MI vs. no CHD/MI (red / blue, as RdBu)
INK, INK2, MUTED, GRID, SURFACE = "#1a1a1a", "#4a4a48", "#8a8984", "#e6e5e0", "#ffffff"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#9ec5f4", "#2a78d6", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 13, "axes.labelsize": 13, "axes.labelcolor": INK2,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "xtick.labelsize": 12, "ytick.labelsize": 12, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#bdbcb5", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 12,
})
NICE = {"age": "Age", "male": "Male sex", "race_eth": "Race/ethnicity", "income_pir": "Income",
        "bmi": "BMI", "smoking": "Smoking", "diabetes": "Diabetes", "hypertension": "Hypertension",
        "total_chol": "Total cholesterol", "hdl_chol": "HDL cholesterol", "egfr": "eGFR",
        "log_nlr": "log NLR", "log_crp": "log hs-CRP", "chd_mi": "CHD/MI"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


def panel(ax, letter, text):
    ax.set_title(f"({letter})  {text}", loc="left")


df = pd.read_parquet(cfg.ANALYSIS_SAMPLE_PARQUET)
y = df[cfg.PRIMARY_OUTCOME].astype(int).to_numpy()
feats = cfg.FEATURE_SETS["M3"]
folds_tab = pd.read_csv(CVDIR / "fold_metrics.csv")
fm = folds_tab[folds_tab.fs == "M3"]

# =====================================================================
# Test-fold predictions of the nested CV (best four, M3)
# =====================================================================


def nested_task(rep, fold, tr, te, algo, class_weight):
    warnings.filterwarnings("ignore")
    pipe, grid = make_pipeline(feats, algo, class_weight=class_weight)
    est, _ = fit_tuned(pipe, grid, df[feats].iloc[tr], y[tr], seed=cfg.RANDOM_SEED + 100 * rep + fold)
    return pd.DataFrame({"repeat": rep, "fold": fold, "algo": algo, "row": te,
                         "p": est.predict_proba(df[feats].iloc[te])[:, 1]})


pred = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame(columns=["repeat", "fold", "algo", "row", "p"])
missing = [a for a in MODELS if a not in set(pred.algo)]
if missing:                                    # run the nested CV only for models not cached yet
    print("Nested CV for the test-fold predictions of", missing, "...")
    imbalance = json.load(open(cfg.DECISIONS_DIR / "imbalance.json"))["decision"]
    cw = "balanced" if imbalance == "class_weight" else None
    out = Parallel(n_jobs=cfg.N_JOBS)(delayed(nested_task)(r, f, tr, te, a, cw) for a in missing
                                      for r, f, tr, te in outer_folds(pd.Series(y), cfg.N_OUTER_REPEATS))
    pred = pd.concat([pred] + out, ignore_index=True)
    pred.to_parquet(CACHE)
pred = pred[pred.algo.isin(list(MODELS))].astype({"row": int, "p": float, "repeat": int, "fold": int})
pred["y"] = y[pred.row]
check = (pred.groupby(["algo", "repeat", "fold"])[["y", "p"]].apply(lambda g: roc_auc_score(g.y, g.p))
         .rename("auc_here").reset_index().merge(fm[["algo", "repeat", "fold", "auc"]]))
print(f"Recomputed test-fold AUCs vs. pipeline: max |diff| = {(check.auc_here - check.auc).abs().max():.4f}")

# =====================================================================
# Data and preprocessing
# =====================================================================
print("Figures")

# 01 cohort -------------------------------------------------------------
flow = pd.read_csv(TAB / "flowchart.csv")
steps = ["All\nparticipants", "Age ≥ 20", "CHD/MI\nanswered", "Examined\n(MEC)", "NLR + hs-CRP\nmeasured"]
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(flow))
ax.bar(x, flow.n - flow.cases, color=CONTROL, width=0.62, label="No CHD/MI")
ax.bar(x, flow.cases, bottom=flow.n - flow.cases, color=CASE, width=0.62, label="CHD/MI")
for xi, (_, r) in zip(x, flow.iterrows()):
    ax.text(xi, r.n + 250, f"{r.n:,}", ha="center", fontsize=13, fontweight="bold", color=INK)
    ax.text(xi, r.n / 2, f"{r.prevalence_pct:.1f}%\ncases", ha="center", va="center", fontsize=11, color=INK)
ax.set_xticks(x, steps)
ax.set_ylabel("Participants")
ax.set_ylim(0, 13200)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right")
save(fig, "01_cohort")

# 02 correlation heatmap -------------------------------------------------
num = df.assign(smoking=df.smoking.map({"never": 0, "former": 1, "current": 2}))
cols = ["age", "male", "income_pir", "bmi", "smoking", "diabetes", "hypertension", "total_chol",
        "hdl_chol", "egfr", "log_nlr", "log_crp", "chd_mi"]
corr = num[cols].astype(float).corr(method="spearman")
fig, ax = plt.subplots(figsize=(10, 8.6))
mask = np.triu(np.ones_like(corr, bool), k=1)
im = ax.imshow(np.ma.array(corr.to_numpy(), mask=mask), cmap="RdBu_r", vmin=-1, vmax=1)
for (i, j), v in np.ndenumerate(corr.to_numpy()):
    if j <= i:
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.5, color="white" if abs(v) > 0.55 else INK)
lab = [NICE[c] for c in cols]
ax.set_xticks(range(len(cols)), lab, rotation=45, ha="right")
ax.set_yticks(range(len(cols)), lab)
for t in ax.get_xticklabels() + ax.get_yticklabels():
    if t.get_text() in ("log NLR", "log hs-CRP", "CHD/MI"):
        t.set_fontweight("bold"); t.set_color(INK)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Spearman correlation")
cb.outline.set_visible(False)
save(fig, "02_correlation_heatmap")

# 03 missing values -----------------------------------------------------
miss = pd.read_csv(TAB / "missingness.csv", index_col=0).pct_missing.reindex(cols[:-1]).fillna(0).sort_values()
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh([NICE[c] for c in miss.index], miss, color=["#0d366b" if v > 10 else "#86b6ef" for v in miss], height=0.7)
for i, v in enumerate(miss):
    ax.text(v + 0.2, i, f"{v:.1f}%", va="center", fontsize=11.5, color=INK)
ax.set_xlabel("Missing values in the analysis sample (%)")
ax.set_xlim(0, 15)
ax.grid(axis="y", visible=False)
save(fig, "03_missing_values")

# 04 marker distributions: raw vs. log, by outcome ----------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
for row, (raw, log, name) in enumerate([("nlr", "log_nlr", "NLR"), ("crp", "log_crp", "hs-CRP")]):
    ax = axes[row, 0]
    v = df[raw].dropna()
    ax.hist(v[v <= v.quantile(0.99)], bins=50, color="#9a9a94", edgecolor="white", linewidth=0.5)
    ax.text(0.97, 0.88, f"skewness {stats.skew(v):.1f}", transform=ax.transAxes, ha="right", fontsize=12)
    ax.set_xlabel(name + (" (mg/L)" if raw == "crp" else ""))
    ax.set_ylabel("Participants")
    panel(ax, "ac"[row], f"{name}, raw")
    ax = axes[row, 1]
    bins = np.linspace(df[log].quantile(0.002), df[log].quantile(0.998), 45)
    xs = np.linspace(bins[0], bins[-1], 200)
    for grp, c, lab in [(0, CONTROL, "No CHD/MI"), (1, CASE, "CHD/MI")]:
        vals = df.loc[y == grp, log].dropna()
        ax.hist(vals, bins=bins, density=True, color=c, alpha=0.45, label=lab)
        ax.plot(xs, stats.gaussian_kde(vals)(xs), color=c, lw=2.5)
    ax.text(0.97, 0.88, f"skewness {stats.skew(df[log].dropna()):.1f}", transform=ax.transAxes, ha="right", fontsize=12)
    ax.set_xlabel(f"log {name}")
    ax.set_ylabel("Density")
    panel(ax, "bd"[row], f"log {name}, by outcome")
    if row == 0:
        ax.legend(loc="upper left")
for ax in axes.flat:
    ax.grid(axis="x", visible=False)
fig.tight_layout(h_pad=2)
save(fig, "04_marker_distributions")

# 05 class imbalance (E3, logistic regression) ------------------------------------
e3 = pd.read_csv(TAB / "e3_imbalance_folds.csv")
e3 = e3[e3.learner == "LR"]
opts = ["none", "class_weight", "oversample", "undersample", "smote"]
olab = ["None", "Class\nweights", "Over-\nsampling", "Under-\nsampling", "SMOTE"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, (col, yl, letter) in zip(axes, [("auc", "ROC-AUC", "a"), ("brier", "Brier score (lower is better)", "b")]):
    g = e3.groupby("option")[col].agg(["mean", "std"]).loc[opts]
    ax.bar(range(len(opts)), g["mean"], yerr=g["std"], capsize=5, width=0.65,
           color=["#1c5cab"] + ["#b7d3f6"] * 4, error_kw=dict(ecolor=INK2, lw=1.3))
    for i, v in enumerate(g["mean"]):
        ax.text(i, v + g["std"].iloc[i] + (0.02 if col == "auc" else 0.005), f"{v:.3f}", ha="center", fontsize=11)
    ax.set_xticks(range(len(opts)), olab)
    ax.set_ylabel(yl)
    ax.grid(axis="x", visible=False)
    panel(ax, letter, yl.split(" (")[0])
axes[0].set_ylim(0, 1.05)
axes[1].set_ylim(0, 0.21)
fig.tight_layout(w_pad=3)
save(fig, "05_class_imbalance")

# 06 single split vs. nested CV ------------------------------------------------------
e4 = pd.read_csv(TAB / "e4_split_variability.csv")
nested = fm[fm.algo == "LR"].auc.mean()
fig, ax = plt.subplots(figsize=(9, 4.8))
n, edges, _ = ax.hist(e4.auc_M3, bins=25, color="#b7d3f6", edgecolor="white")
xs = np.linspace(0.79, 0.93, 200)
ax.plot(xs, stats.gaussian_kde(e4.auc_M3)(xs) * len(e4) * (edges[1] - edges[0]), color="#1c5cab", lw=2.5)
ax.axvline(nested, color="#0d366b", lw=2.5, ls="--")
ax.text(nested + 0.002, ax.get_ylim()[1] * 0.93, f"repeated nested CV: {nested:.3f}", color="#0d366b",
        fontsize=12, fontweight="bold")
ax.set_xlabel("Test ROC-AUC of logistic regression in 200 random 80/20 splits")
ax.set_ylabel("Splits")
ax.grid(axis="x", visible=False)
save(fig, "06_single_split_variability")

# =====================================================================
# Results
# =====================================================================

# 07 odds ratios (forest plot) ------------------------------------------------------
odds = pd.read_csv(TAB / "assoc_odds_ratios.csv")
odds = odds[~odds.adjusted_for_other_marker & (odds.analysis == "Median + indicator (primary)")]
sens = pd.read_csv(TAB / "sensitivity_association.csv")
rowlab = ["Age + sex", "All risk factors (primary)", "+ lipid-lowering drugs", "Survey-weighted",
          "hs-CRP > 10 mg/L excluded"]
sens_map = {"Survey-weighted": "Survey-weighted (US population)", "hs-CRP > 10 mg/L excluded": "Exclude hs-CRP > 10 mg/L"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, mk, letter, c in zip(axes, ["NLR", "hs-CRP"], "ab", [CASE, "#2a78d6"]):
    vals = []
    for m in ("Model 1", "Model 2", "Model 3"):
        r = odds[(odds.marker == mk) & (odds.model == m)].iloc[0]
        vals.append((r["or"], r.lo, r.hi))
    for lab in rowlab[3:]:
        r = sens[sens.analysis == sens_map[lab]].iloc[0]
        vals.append((r[f"{mk}_or"], r[f"{mk}_lo"], r[f"{mk}_hi"]))
    ax.axvline(1, color=MUTED, lw=1.2, ls="--")
    for yi, (o, lo, hi) in enumerate(vals):
        ax.plot([lo, hi], [yi, yi], color=c, lw=2.5)
        ax.plot(o, yi, "D" if yi == 1 else "o", color=c, ms=11 if yi == 1 else 8, markeredgecolor="white")
        ax.text(1.03, yi, f"{o:.2f} ({lo:.2f}–{hi:.2f})", transform=ax.get_yaxis_transform(), va="center",
                fontsize=11.5, fontweight="bold" if yi == 1 else "normal")
    ax.set_xscale("log")
    ax.set_xticks([0.8, 1, 1.25, 1.5], ["0.8", "1", "1.25", "1.5"])
    ax.minorticks_off()
    ax.set_xlim(0.75, 1.6)
    ax.set_xlabel("Odds ratio per SD (95% CI)")
    ax.grid(axis="y", visible=False)
    panel(ax, letter, mk)
axes[0].set_yticks(range(len(rowlab)), rowlab)
axes[0].invert_yaxis()
fig.tight_layout(w_pad=11)
save(fig, "07_odds_ratios")

# 08 discrimination by feature set (logistic regression) -----------------------------
ladder = [("M4-CRP", "hs-CRP\nalone"), ("M4-NLR", "NLR\nalone"), ("M0", "Age +\nsex"),
          ("M1", "+ demo-\ngraphics"), ("M2", "+ risk\nfactors"), ("M3", "+ NLR +\nhs-CRP")]
lr = folds_tab[folds_tab.algo == "LR"].groupby("fs").auc.agg(["mean", "std"]).loc[[k for k, _ in ladder]]
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(len(lr)), lr["mean"], yerr=lr["std"], capsize=5, width=0.65,
       color=["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b"], error_kw=dict(ecolor=INK2, lw=1.3))
for i, v in enumerate(lr["mean"]):
    ax.text(i, v + lr["std"].iloc[i] + 0.015, f"{v:.3f}", ha="center", fontsize=12, fontweight="bold")
ax.axhline(0.5, color=MUTED, lw=1.2, ls="--")
ax.text(-0.45, 0.515, "chance", color=MUTED, fontsize=11)
ax.set_xticks(range(len(lr)), [l for _, l in ladder])
ax.set_ylabel("ROC-AUC, logistic regression")
ax.set_ylim(0, 1)
ax.grid(axis="x", visible=False)
save(fig, "08_discrimination_by_feature_set")

# 09 grouped bar chart of all metrics -----------------------------------------------
metrics = [("auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("thr_sensitivity", "Sensitivity"),
           ("thr_specificity", "Specificity"), ("thr_precision", "Precision"), ("thr_f1", "F1 score")]
fig, ax = plt.subplots(figsize=(13, 5.2))
w = 0.2
for k, (a, m) in enumerate(MODELS.items()):
    g = fm[fm.algo == a]
    ax.bar(np.arange(len(metrics)) + (k - 1.5) * w, [g[c].mean() for c, _ in metrics],
           yerr=[g[c].std() for c, _ in metrics], width=w, color=m["color"], label=m["name"],
           capsize=3, error_kw=dict(ecolor=INK2, lw=1), edgecolor="white", linewidth=0.8)
ax.set_xticks(range(len(metrics)), [l for _, l in metrics])
ax.set_ylabel("Test score (mean ± SD, 15 folds)")
ax.set_ylim(0, 1)
ax.grid(axis="x", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
save(fig, "09_model_metrics")

# 10 / 11 ROC and PR curves per outer fold ---------------------------------------------
grid_x = np.linspace(0, 1, 201)
for kind in ("roc", "pr"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), sharex=True, sharey=True)
    for ax, letter, (a, m) in zip(axes.flat, "abcd", MODELS.items()):
        curves = []
        for _, g in pred[pred.algo == a].groupby(["repeat", "fold"]):
            if kind == "roc":
                fpr, tpr, _ = roc_curve(g.y, g.p)
                ax.plot(fpr, tpr, color=m["color"], lw=0.8, alpha=0.3)
                curves.append(np.interp(grid_x, fpr, tpr))
            else:
                prec, rec, _ = precision_recall_curve(g.y, g.p)
                ax.plot(rec, prec, color=m["color"], lw=0.8, alpha=0.3)
                curves.append(np.interp(grid_x, rec[::-1], prec[::-1]))
        g = fm[fm.algo == a]
        if kind == "roc":
            ax.plot(grid_x, np.mean(curves, axis=0), color=m["color"], lw=3,
                    label=f"mean of 15 folds\nAUC {g.auc.mean():.3f} ± {g.auc.std():.3f}")
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls="--", label="chance")
            ax.legend(loc="lower right")
        else:
            ax.plot(grid_x, np.mean(curves, axis=0), color=m["color"], lw=3,
                    label=f"mean of 15 folds\nAP {g.pr_auc.mean():.3f} ± {g.pr_auc.std():.3f}")
            ax.axhline(y.mean(), color=MUTED, lw=1.2, ls="--", label="no skill (7.4%)")
            ax.legend(loc="upper right")
        panel(ax, letter, m["name"])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    for ax in axes[1]:
        ax.set_xlabel("False positive rate" if kind == "roc" else "Recall (sensitivity)")
    for ax in axes[:, 0]:
        ax.set_ylabel("True positive rate" if kind == "roc" else "Precision")
    fig.tight_layout(h_pad=2.5, w_pad=2)
    save(fig, "10_roc_curves" if kind == "roc" else "11_pr_curves")

# 12 confusion matrices (Youden threshold from the training folds, % of the true class) ---------
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for ax, letter, (a, m) in zip(axes.flat, "abcd", MODELS.items()):
    g = fm[fm.algo == a][["thr_tn", "thr_fp", "thr_fn", "thr_tp"]].sum()
    pct = np.array([[g.thr_tn, g.thr_fp], [g.thr_fn, g.thr_tp]])
    pct = pct / pct.sum(axis=1, keepdims=True) * 100
    ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(pct):
        ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=17, fontweight="bold",
                color="white" if v > 55 else INK)
    ax.set_xticks([0, 1], ["No CHD/MI", "CHD/MI"])
    ax.set_yticks([0, 1], ["No CHD/MI", "CHD/MI"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    panel(ax, letter, m["name"])
fig.tight_layout(h_pad=3, w_pad=3)
save(fig, "12_confusion_matrices")

# 13 calibration (each person once: test folds of the first repeat) ----------------------------
fig, ax = plt.subplots(figsize=(7.5, 6.5))
ax.plot([0, 0.45], [0, 0.45], color=MUTED, lw=1.2, ls="--", label="perfect calibration")
for a, m in MODELS.items():
    d = pred[(pred.algo == a) & (pred.repeat == 0)].copy()
    d["bin"] = pd.qcut(d.p.rank(method="first"), 10, labels=False)
    c = d.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"))
    ax.plot(c.p, c.y, marker="o", color=m["color"], lw=2.5, ms=7, markeredgecolor="white", label=m["name"])
ax.set_xlim(0, 0.45)
ax.set_ylim(0, 0.45)
ax.set_xlabel("Predicted risk (mean per decile)")
ax.set_ylabel("Observed share with CHD/MI")
ax.legend(loc="upper left")
save(fig, "13_calibration")


# 14 / 15 paired bars: M2 vs. M3, and M3 vs. L1-selected pool ------------------------------------
def paired_bars(name, pairs, deltas, labels, fmt):
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.36
    for k, (a, m) in enumerate(MODELS.items()):
        for j, sub in enumerate(pairs[a]):
            ax.bar(k + (j - 0.5) * w, sub.mean(), yerr=sub.std(), width=w, capsize=4, color=m["color"],
                   alpha=0.4 if j == 0 else 1, edgecolor="white", error_kw=dict(ecolor=INK2, lw=1))
        d = deltas.loc[a]
        ax.text(k, 0.45, f"Δ {fmt.format(d.delta_auc)}\n({fmt.format(d.lo)}\nto {fmt.format(d.hi)})".replace("-", "−"),
                ha="center", va="center", fontsize=12, color="white", fontweight="bold",
                bbox=dict(facecolor=m["color"], edgecolor="none", pad=4))
    ax.set_xticks(range(len(MODELS)), [m["name"] for m in MODELS.values()])
    ax.set_ylabel("ROC-AUC (mean ± SD, 15 folds)")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[matplotlib.patches.Patch(color="#8a8984", alpha=0.4, label=labels[0]),
                       matplotlib.patches.Patch(color="#4a4a48", label=labels[1])],
              loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    save(fig, name)


gain = pd.read_csv(TAB / "main_marker_gain.csv").set_index("algo")
paired_bars("14_marker_gain",
            {a: [folds_tab[(folds_tab.algo == a) & (folds_tab.fs == fs)].auc for fs in ("M2", "M3")] for a in MODELS},
            gain, ["M2: risk factors", "M3: risk factors + NLR + hs-CRP"], "{:+.4f}")
l1f = pd.read_csv(CVDIR / "fold_metrics_l1_selection.csv")
l1c = pd.read_csv(TAB / "l1sel_comparisons.csv").query("comparison == 'S3sel vs M3'").set_index("algo")
paired_bars("15_l1_feature_selection",
            {a: [fm[fm.algo == a].auc, l1f[(l1f.algo == a) & (l1f.fs == "S3sel")].auc] for a in MODELS},
            l1c, ["13 literature variables (M3)", "L1-selected from 39 variables"], "{:+.3f}")

# 16 SHAP beeswarm per model -----------------------------------------------------------------
import shap  # noqa: E402

print("   SHAP (permutation explainer, 300 people per model) ...")
cats = {c: sorted(df[c].dropna().unique()) for c in ("race_eth", "smoking")}
Xnum = df[feats].copy()
for c, levels in cats.items():
    Xnum[c] = Xnum[c].map({v: i for i, v in enumerate(levels)})
Xnum = Xnum.astype(float)
Xfill = Xnum.fillna(Xnum.median())


def to_frame(A):
    d = pd.DataFrame(A, columns=feats)
    for c, levels in cats.items():
        d[c] = np.array(levels, dtype=object)[np.clip(np.round(d[c]).astype(int), 0, len(levels) - 1)]
    return d


rng = np.random.default_rng(cfg.RANDOM_SEED)
expl = Xfill.iloc[rng.choice(len(df), 300, replace=False)]
bg = shap.sample(Xfill, 100, random_state=cfg.RANDOM_SEED)
shap_cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bp", ["#2a78d6", "#a07fd6", "#d03b3b"])
def shap_values(a):
    warnings.filterwarnings("ignore")
    pipe, _ = make_pipeline(feats, a)
    best = fm[fm.algo == a].best_params.mode().iloc[0]
    pipe.set_params(**{"clf__" + k: v for k, v in json.loads(best).items()})
    pipe.fit(df[feats], y)
    return shap.PermutationExplainer(lambda A: pipe.predict_proba(to_frame(A))[:, 1], bg)(expl.to_numpy()).values


SHAP_CACHE = ROOT / "newagy" / "data" / "shap_values_report_models.npz"
cached = dict(np.load(SHAP_CACHE)) if SHAP_CACHE.exists() else {}
todo = [a for a in MODELS if a not in cached]
if todo:                                       # one process per model, cached (participant-level, not pushed)
    cached.update(zip(todo, Parallel(n_jobs=len(todo))(delayed(shap_values)(a) for a in todo)))
    np.savez(SHAP_CACHE, **cached)
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
order = None
for ax, letter, (a, m) in zip(axes.flat, "abcd", MODELS.items()):
    vals = cached[a]
    if order is None:
        order = np.argsort(np.abs(vals).mean(axis=0))      # order from logistic regression, same in every panel
    for row, j in enumerate(order):
        v = vals[:, j]
        fv = expl.iloc[:, j].to_numpy()
        lo, hi = np.percentile(fv, [5, 95])
        fv = np.clip((fv - lo) / (hi - lo + 1e-9), 0, 1)
        counts, edges = np.histogram(v, bins=40)
        b = np.clip(np.digitize(v, edges) - 1, 0, 39)
        jit = np.zeros(len(v))
        for k in range(40):
            sel = np.where(b == k)[0]
            jit[sel] = (np.arange(len(sel)) - (len(sel) - 1) / 2) * 0.4 / max(counts.max(), 1)
        ax.scatter(v, row + jit, c=fv, cmap=shap_cmap, vmin=0, vmax=1, s=10, linewidths=0, alpha=0.9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(order)), [NICE[feats[j]] for j in order])
    for t in ax.get_yticklabels():
        if t.get_text() in ("log NLR", "log hs-CRP"):
            t.set_fontweight("bold"); t.set_color(INK)
    ax.set_xlabel("SHAP value (change in predicted risk)")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.grid(axis="y", visible=False)
    panel(ax, letter, m["name"])
fig.subplots_adjust(hspace=0.3, wspace=0.45, right=0.88)
cax = fig.add_axes([0.915, 0.3, 0.012, 0.4])
cb = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=shap_cmap), cax=cax, ticks=[0, 1])
cb.ax.set_yticklabels(["low", "high"])
cb.set_label("Feature value")
cb.outline.set_visible(False)
save(fig, "16_shap_summary")

# 17 k-NN map ------------------------------------------------------------------------------
Z = Pipeline(make_preprocessor(feats, drop_first=False)).fit_transform(df[feats], y).to_numpy(float)
emb = TSNE(2, metric="manhattan", perplexity=50, init="pca", random_state=cfg.RANDOM_SEED).fit_transform(Z)
risk = pred[(pred.algo == "kNN") & (pred.repeat == 0)].set_index("row").p.sort_index().to_numpy()
smoke = np.array([str(v) for v in df.smoking.tolist()])
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
o = np.argsort(risk)
sc = axes[0].scatter(emb[o, 0], emb[o, 1], c=risk[o], cmap=BLUES, vmin=0, vmax=np.quantile(risk, 0.99), s=7,
                     linewidths=0)
cb = fig.colorbar(sc, ax=axes[0], fraction=0.04, pad=0.02)
cb.set_label("Predicted risk (k-NN)")
cb.outline.set_visible(False)
panel(axes[0], "a", "Predicted risk")
axes[1].scatter(emb[y == 0, 0], emb[y == 0, 1], s=6, color=CONTROL, linewidths=0, alpha=0.7, label="No CHD/MI")
axes[1].scatter(emb[y == 1, 0], emb[y == 1, 1], s=16, color=CASE, linewidths=0, label="CHD/MI")
for g in ("never", "former", "current"):
    cx, cy = np.median(emb[smoke == g], axis=0)
    axes[1].text(cx, cy, f"{g} smokers", ha="center", va="center", fontsize=13, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=2))
axes[1].legend(loc="lower left", markerscale=2.5)
panel(axes[1], "b", "Observed CHD/MI")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.grid(False)
fig.tight_layout(w_pad=3)
save(fig, "17_knn_map")
print("Written to", OUT.relative_to(ROOT))
