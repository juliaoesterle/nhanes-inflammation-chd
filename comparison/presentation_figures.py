"""
Clean figures for the presentation: one message per figure, large text, no subtitles or footnotes.
Models: the best four by mean ROC-AUC on M3 (logistic regression, elastic net, k-NN, SVM).

Reads the shared pipeline results (newagy/results, newagy/data); only the calibration curves and the
k-NN map are computed here (out-of-fold, ~2 min).

    python comparison/presentation_figures.py
Output: comparison/presentation_figures/*.png (and .pdf)
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "newagy"), str(ROOT / "newagy" / "modules")]
import config as cfg  # noqa: E402
from pipeline_factory import make_pipeline, make_preprocessor  # noqa: E402

TAB = ROOT / "newagy" / "results" / "tables"
CV = ROOT / "newagy" / "results" / "cv"
OUT = Path(__file__).resolve().parent / "presentation_figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- style: large text, recessive axes, fixed colour per model ------------------------
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
CASE, CONTROL, NEUTRAL = "#eb6834", "#b9b8b0", "#2a78d6"
MODELS = {  # best four, same colours as in comparison/figures
    "LR": {"name": "Logistic regression", "color": "#2a78d6", "marker": "o"},
    "EN": {"name": "Elastic net", "color": "#eb6834", "marker": "s"},
    "kNN": {"name": "k-NN", "color": "#eda100", "marker": "D"},
    "SVM": {"name": "SVM", "color": "#e87ba4", "marker": "v"},
}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 15, "axes.titlesize": 18, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlepad": 14, "axes.labelsize": 15, "axes.labelcolor": INK2,
    "xtick.labelsize": 14, "ytick.labelsize": 15, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 1, "legend.frameon": False,
    "legend.fontsize": 14, "font.family": "DejaVu Sans",
})
W, H = 11, 6     # 16:9-ish
DOT = dict(ms=11, capsize=0, elinewidth=3, markeredgecolor=SURFACE, markeredgewidth=1.8)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


def clean_y(ax):
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def dot_rows(ax, labels, est, lo, hi, colors, markers, text, ref=None, text_x=1.02):
    """Horizontal estimate + 95% CI per row, value written to the right of the plot."""
    y = np.arange(len(labels))
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1.5, ls="--", zorder=1)
    for yi, e, l, h, c, m, t in zip(y, est, lo, hi, colors, markers, text):
        ax.errorbar(e, yi, xerr=[[e - l], [h - e]], fmt=m, color=c, ecolor=c, zorder=3, **DOT)
        ax.text(text_x, yi, t, transform=ax.get_yaxis_transform(), va="center", fontsize=15, color=INK)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.grid(axis="x")
    clean_y(ax)


def ci(v, lo, hi, d=3, sign=False):
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{f.format(v)}  ({f.format(lo)} to {f.format(hi)})".replace("-", "−")


df = pd.read_parquet(cfg.ANALYSIS_SAMPLE_PARQUET)
y_all = df[cfg.PRIMARY_OUTCOME].astype(int).to_numpy()
perf = pd.read_csv(TAB / "main_performance.csv")
folds = pd.read_csv(CV / "fold_metrics.csv")
J = folds.groupby(["algo", "fs"]).size().iloc[0]
from scipy import stats  # noqa: E402
q = stats.t.ppf(0.975, J - 1) * np.sqrt(1 / J + 1 / 4)        # Nadeau-Bengio corrected interval
perf = perf.assign(lo=perf.auc - q * perf.auc_sd, hi=perf.auc + q * perf.auc_sd)

# =====================================================================
# Part 1: the data and the preprocessing
# =====================================================================
print("Data and preprocessing")

# 01 cohort ----------------------------------------------------------
flow = pd.read_csv(TAB / "flowchart.csv")
names = ["All NHANES participants", "Adults (≥ 20 years)", "Answered CHD/MI questions",
         "Examined in the mobile centre", "NLR and hs-CRP measured"]
fig, ax = plt.subplots(figsize=(W, H))
yy = np.arange(len(flow))
ax.barh(yy, flow.n, color=CONTROL, height=0.62)
ax.barh(yy, flow.cases, color=CASE, height=0.62)
ax.barh(yy[-1], flow.n.iloc[-1], color=NEUTRAL, height=0.62)
ax.barh(yy[-1], flow.cases.iloc[-1], color=CASE, height=0.62)
for yi, (_, r) in zip(yy, flow.iterrows()):
    ax.text(r.n + 150, yi, f"{r.n:,}", va="center", fontsize=16, color=INK, fontweight="bold")
    ax.text(r.n + 2500, yi, f"{r.cases} with CHD/MI ({r.prevalence_pct:.1f}%)", va="center",
            fontsize=14, color=INK2)
ax.set_yticks(yy, names)
ax.invert_yaxis()
ax.set_xlim(0, 19500)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
clean_y(ax)
ax.set_title("5,538 adults in the analysis, 412 (7.4%) with CHD/MI")
save(fig, "01_cohort")

# 02 data cleaning -----------------------------------------------------
clean = pd.read_csv(TAB / "cleaning_summary.csv").set_index("reason").cells
lab = {"non_numeric": "Text in numeric columns", "non_response": "“Refused” / “Don’t know” codes",
       "out_of_range": "Values outside the codebook range"}
fig, ax = plt.subplots(figsize=(W, 4.2))
yy = np.arange(len(clean))
ax.barh(yy, clean.to_numpy(), color=NEUTRAL, height=0.6)
for yi, v in zip(yy, clean.to_numpy()):
    ax.text(v * 1.15, yi, f"{v:,} cells", va="center", fontsize=16, color=INK)
ax.set_xscale("log")
ax.set_xlim(10, 3e6)
ax.set_xticks([])
ax.minorticks_off()
ax.spines["bottom"].set_visible(False)
ax.set_yticks(yy, [lab[r] for r in clean.index])
ax.invert_yaxis()
clean_y(ax)
ax.set_title("Every invalid value was set to missing, checked against the codebook")
save(fig, "02_data_cleaning")

# 03 missing values in the model variables ----------------------------
miss = pd.read_csv(TAB / "missingness.csv", index_col=0).pct_missing
nice = {"income_pir": "Income", "egfr": "eGFR", "hypertension": "Hypertension", "hdl_chol": "HDL cholesterol",
        "total_chol": "Total cholesterol", "bmi": "BMI", "smoking": "Smoking", "diabetes": "Diabetes",
        "race_eth": "Race/ethnicity", "age": "Age", "male": "Sex", "log_nlr": "NLR", "log_crp": "hs-CRP"}
m = miss.reindex(list(nice)).fillna(0).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(W, H))
yy = np.arange(len(m))
ax.barh(yy, m.to_numpy(), color=[CASE if v > 10 else NEUTRAL for v in m], height=0.65)
for yi, v in zip(yy, m.to_numpy()):
    ax.text(v + 0.2, yi, f"{v:.1f}%", va="center", fontsize=14, color=INK)
ax.set_yticks(yy, [nice[v] for v in m.index])
ax.invert_yaxis()
ax.set_xlim(0, 15)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
clean_y(ax)
ax.set_title("Only income has many missing values → median + missing indicator")
save(fig, "03_missing_values")

# 04 log transformation of the markers ---------------------------------
fig, axes = plt.subplots(2, 2, figsize=(W, H))
for row, (raw, log, name, unit) in enumerate([("nlr", "log_nlr", "NLR", ""), ("crp", "log_crp", "hs-CRP", " (mg/L)")]):
    for col, (var, xl) in enumerate([(raw, f"{name}{unit}"), (log, f"log {name}")]):
        ax = axes[row, col]
        v = df[var].dropna()
        if col == 0:
            v = v[v <= v.quantile(0.995)]
        ax.hist(v, bins=45, color=NEUTRAL if col else CONTROL, edgecolor=SURFACE, linewidth=0.6)
        sk = stats.skew(df[var].dropna())
        ax.text(0.97, 0.88, f"skewness {sk:.1f}", transform=ax.transAxes, ha="right", fontsize=15,
                color=INK, fontweight="bold" if col else "normal")
        ax.set_xlabel(xl, fontsize=15)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
axes[0, 0].set_title("Raw", fontsize=17)
axes[0, 1].set_title("Log-transformed", fontsize=17)
fig.subplots_adjust(hspace=0.55, wspace=0.12)
save(fig, "04_log_transformation")

# 05 markers by outcome --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(W, H * 0.8))
for ax, (var, name, ticks) in zip(axes, [("nlr", "NLR", [0.5, 1, 2, 4, 8]), ("crp", "hs-CRP (mg/L)", [0.1, 0.3, 1, 3, 10])]):
    data = [df.loc[y_all == 0, var].dropna(), df.loc[y_all == 1, var].dropna()]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=2.5), whiskerprops=dict(color=MUTED, lw=1.5),
                    capprops=dict(color=MUTED, lw=1.5))
    for patch, c in zip(bp["boxes"], [CONTROL, CASE]):
        patch.set(facecolor=c, edgecolor=c)
    for i, d in enumerate(data, start=1):
        ax.text(d.median(), i + 0.42, f"median {d.median():.2f}", ha="center", fontsize=14, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(f"{name}, log scale")
    ax.set_yticks([1, 2], ["No CHD/MI", "CHD/MI"])
    ax.set_ylim(0.4, 2.75)
    clean_y(ax)
axes[1].set_yticks([1, 2], ["", ""])
axes[0].set_title("NLR is higher in people with CHD/MI, hs-CRP barely differs")
fig.subplots_adjust(wspace=0.08)
save(fig, "05_markers_by_outcome")

# 06 imbalance: weighting/resampling ------------------------------------
e3 = pd.read_csv(TAB / "e3_imbalance_summary.csv")
e3 = e3[e3.learner == "LR"].set_index("option").loc[["none", "class_weight", "oversample", "undersample", "smote"]]
lab = ["None (chosen)", "Class weights", "Oversampling", "Undersampling", "SMOTE"]
fig, axes = plt.subplots(1, 2, figsize=(W, H * 0.85), sharey=True)
yy = np.arange(len(e3))
cols = [NEUTRAL] + [CONTROL] * 4
for ax, (col, xl, fmt) in zip(axes, [("auc", "ROC-AUC (higher = better)", "{:.3f}"),
                                     ("brier", "Brier score (lower = better)", "{:.3f}")]):
    ax.barh(yy, e3[col], color=cols, height=0.62)
    for yi, v in zip(yy, e3[col]):
        ax.text(v * 1.02, yi, fmt.format(v), va="center", fontsize=14, color=INK)
    ax.set_xlabel(xl)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    clean_y(ax)
axes[0].set_xlim(0, 1.1)
axes[1].set_xlim(0, 0.2)
axes[0].set_yticks(yy, lab)
axes[0].invert_yaxis()
axes[0].set_title("Rebalancing the classes doesn’t help discrimination but triples the error")
fig.subplots_adjust(wspace=0.25)
save(fig, "06_class_imbalance")

# 07 one split vs. repeated nested CV -------------------------------------
e4 = pd.read_csv(TAB / "e4_split_variability.csv")
nested = perf.set_index(["algo", "fs"]).loc[("LR", "M3"), "auc"]
fig, ax = plt.subplots(figsize=(W, H * 0.85))
ax.hist(e4.auc_M3, bins=24, color=CONTROL, edgecolor=SURFACE, linewidth=1)
ax.axvline(nested, color=NEUTRAL, lw=3.5)
top = ax.get_ylim()[1]
ax.text(nested + 0.002, top * 0.93, f"repeated nested CV\n{nested:.3f}", color=NEUTRAL, fontsize=15,
        fontweight="bold", va="top")
ax.text(e4.auc_M3.min(), top * 0.93, f"200 random 80/20 splits:\n{e4.auc_M3.min():.2f} to {e4.auc_M3.max():.2f}",
        fontsize=15, color=INK2, va="top")
ax.set_xlabel("Test ROC-AUC of the same model (logistic regression, M3)")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_title("One test split is luck, so we used repeated nested cross-validation")
save(fig, "07_single_split_vs_nested_cv")

# =====================================================================
# Part 2: results
# =====================================================================
print("Results")

# 08 odds ratios -----------------------------------------------------------
odds = pd.read_csv(TAB / "assoc_odds_ratios.csv")
odds = odds[~odds.adjusted_for_other_marker & (odds.analysis == "Median + indicator (primary)")]
rows = []
for mk in ("NLR", "hs-CRP"):
    for model, lab in (("Model 1", "age, sex"), ("Model 2", "all risk factors")):
        r = odds[(odds.marker == mk) & (odds.model == model)].iloc[0]
        rows.append({"label": f"{mk}: {lab}", **r[["or", "lo", "hi", "p"]].to_dict(), "mk": mk})
o = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(W, H * 0.8))
dot_rows(ax, o.label, o["or"], o.lo, o.hi, [CASE if mk == "NLR" else NEUTRAL for mk in o.mk],
         ["o"] * 4, [f"OR {r['or']:.2f}  ({r.lo:.2f}–{r.hi:.2f})" for _, r in o.iterrows()], ref=1)
ax.set_xscale("log")
ax.set_xticks([0.8, 1, 1.2, 1.4], ["0.8", "1", "1.2", "1.4"])
ax.minorticks_off()
ax.set_xlim(0.78, 1.45)
ax.set_xlabel("Odds ratio for CHD/MI per SD (95% CI)")
ax.axhline(1.5, color=GRID, lw=1)
ax.set_title("NLR stays associated after adjustment, hs-CRP does not")
save(fig, "08_odds_ratios")

# 09 what drives discrimination (logistic regression) ------------------------
ladder = [("M4-CRP", "hs-CRP alone"), ("M4-NLR", "NLR alone"), ("M0", "Age + sex"),
          ("M2", "All risk factors"), ("M3", "Risk factors + NLR + hs-CRP")]
lad = perf[perf.algo == "LR"].set_index("fs").loc[[k for k, _ in ladder]]
fig, ax = plt.subplots(figsize=(W, H * 0.85))
cols = [CONTROL, CONTROL, NEUTRAL, NEUTRAL, CASE]
dot_rows(ax, [l for _, l in ladder], lad.auc, lad.lo, lad.hi, cols, ["o"] * 5,
         [f"{v:.2f}" for v in lad.auc], ref=0.5)
ax.text(0.505, 4.45, "chance", color=MUTED, fontsize=13)
ax.set_xlim(0.45, 0.92)
ax.set_xlabel("ROC-AUC, logistic regression (95% CI)")
ax.set_title("Discrimination comes from the risk factors, not the markers")
save(fig, "09_discrimination_by_feature_set")

# 10 model performance (best four, M3) -------------------------------------
p4 = perf[perf.fs == "M3"].set_index("algo").loc[list(MODELS)]
fig, ax = plt.subplots(figsize=(W, H * 0.75))
dot_rows(ax, [m["name"] for m in MODELS.values()], p4.auc, p4.lo, p4.hi,
         [m["color"] for m in MODELS.values()], [m["marker"] for m in MODELS.values()],
         [f"{v:.3f}" for v in p4.auc])
ax.set_xlim(0.83, 0.90)
ax.set_xlabel("ROC-AUC, risk factors + markers (95% CI)")
ax.set_title("All four models discriminate equally well")
save(fig, "10_model_performance")

# 11 marker gain (H1c) --------------------------------------------------------
gain = pd.read_csv(TAB / "main_marker_gain.csv").set_index("algo").loc[list(MODELS)]
fig, ax = plt.subplots(figsize=(W, H * 0.75))
ax.axvspan(0.01, 0.02, color=GRID, alpha=0.6, lw=0, zorder=0)
ax.text(0.0103, 3.35, "relevant gain", color=INK2, fontsize=13)
dot_rows(ax, [m["name"] for m in MODELS.values()], gain.delta_auc, gain.lo, gain.hi,
         [m["color"] for m in MODELS.values()], [m["marker"] for m in MODELS.values()],
         [f"{v:+.3f}".replace("-", "−") for v in gain.delta_auc], ref=0)
ax.set_xlim(-0.01, 0.02)
ax.set_xlabel("Change in ROC-AUC when adding NLR + hs-CRP (95% CI)")
ax.set_title("Adding the markers doesn’t improve discrimination")
save(fig, "11_marker_gain")

# 12 calibration (out of fold, most frequently tuned setting) --------------------
print("   computing out-of-fold predictions for the calibration curves ...")
feats = cfg.FEATURE_SETS["M3"]
X = df[feats]
cvk = StratifiedKFold(5, shuffle=True, random_state=cfg.RANDOM_SEED)
imbalance = json.load(open(cfg.DECISIONS_DIR / "imbalance.json"))["decision"]
cw = "balanced" if imbalance == "class_weight" else None
oof = {}
for a in MODELS:
    pipe, _ = make_pipeline(feats, a, class_weight=cw)
    best = folds[(folds.algo == a) & (folds.fs == "M3")].best_params.mode().iloc[0]
    pipe.set_params(**{"clf__" + k: v for k, v in json.loads(best).items()})
    oof[a] = cross_val_predict(pipe, X, y_all, cv=cvk, method="predict_proba")[:, 1]
fig, ax = plt.subplots(figsize=(W * 0.75, H))
ax.plot([0, 0.4], [0, 0.4], color=MUTED, lw=1.5, ls="--")
ax.text(0.3, 0.27, "perfect", color=MUTED, fontsize=14, rotation=0)
for a, mm in MODELS.items():
    d = pd.DataFrame({"p": oof[a], "y": y_all})
    d["bin"] = pd.qcut(d.p.rank(method="first"), 10, labels=False)
    c = d.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"))
    ax.plot(c.p, c.y, marker=mm["marker"], color=mm["color"], lw=2.5, ms=9, markeredgecolor=SURFACE,
            label=mm["name"])
ax.set_xlim(0, 0.4)
ax.set_ylim(0, 0.4)
ax.set_xlabel("Predicted risk (mean per decile)")
ax.set_ylabel("Observed share with CHD/MI")
ax.grid(True)
ax.legend(loc="upper left")
ax.set_title("k-NN underestimates the highest risks")
save(fig, "12_calibration")

# 13 permutation importance ranks ----------------------------------------------------
ranks = pd.read_csv(TAB / "permutation_importance_ranks.csv", index_col=0)[list(MODELS)]
ranks = ranks.loc[ranks.mean(axis=1).sort_values().index]
nice_imp = {**nice, "log_nlr": "NLR", "log_crp": "hs-CRP"}
fig, ax = plt.subplots(figsize=(W * 0.8, H * 1.15))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#104281", "#3987e5", "#e3eefc"])
ax.imshow(ranks.to_numpy(), cmap=cmap, vmin=1, vmax=len(ranks), aspect="auto")
for (i, j), v in np.ndenumerate(ranks.to_numpy()):
    ax.text(j, i, int(v), ha="center", va="center", fontsize=14, color=SURFACE if v <= 6 else INK)
ax.set_xticks(range(len(MODELS)), [m["name"].replace(" ", "\n") for m in MODELS.values()], fontsize=14)
ax.xaxis.tick_top()
ax.set_yticks(range(len(ranks)), [nice_imp.get(v, v) for v in ranks.index])
for lbl in ax.get_yticklabels():
    if lbl.get_text() in ("NLR", "hs-CRP"):
        lbl.set_fontweight("bold"); lbl.set_color(CASE)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Variable importance rank (1 = most important)", pad=55)
save(fig, "13_variable_importance")

# 14 L1 feature selection ----------------------------------------------------------
l1 = pd.read_csv(TAB / "l1sel_comparisons.csv")
l1 = l1[l1.comparison == "S3sel vs M3"].set_index("algo").loc[list(MODELS)]
fig, ax = plt.subplots(figsize=(W, H * 0.75))
dot_rows(ax, [m["name"] for m in MODELS.values()], l1.delta_auc, l1.lo, l1.hi,
         [m["color"] for m in MODELS.values()], [m["marker"] for m in MODELS.values()],
         [f"{v:+.3f}".replace("-", "−") for v in l1.delta_auc], ref=0)
ax.set_xlim(-0.02, 0.02)
ax.set_xlabel("ROC-AUC: L1-selected 39-variable pool minus our 13 variables (95% CI)")
ax.set_title("A data-driven variable selection doesn’t beat the literature set")
save(fig, "14_l1_feature_selection")

# 15 k-NN map ------------------------------------------------------------------
print("   computing the k-NN map ...")
Z = Pipeline(make_preprocessor(feats, drop_first=False)).fit_transform(X, y_all).to_numpy(float)
emb = TSNE(2, metric="manhattan", perplexity=50, init="pca", random_state=cfg.RANDOM_SEED).fit_transform(Z)
smoke = np.array([str(v) for v in df["smoking"].tolist()])
fig, axes = plt.subplots(1, 2, figsize=(W * 1.25, H))
risk = oof["kNN"]
o_ = np.argsort(risk)
seq = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#e3eefc", "#86b6ef", "#2a78d6", "#104281"])
sc = axes[0].scatter(emb[o_, 0], emb[o_, 1], c=risk[o_], cmap=seq, vmin=0, vmax=np.quantile(risk, 0.99),
                     s=7, linewidths=0)
cb = fig.colorbar(sc, ax=axes[0], fraction=0.045, pad=0.02, location="left")
cb.set_label("Predicted risk", fontsize=15)
cb.outline.set_visible(False)
axes[0].set_title("Risk predicted by k-NN")
axes[1].scatter(emb[y_all == 0, 0], emb[y_all == 0, 1], s=6, color=CONTROL, linewidths=0, label="No CHD/MI")
axes[1].scatter(emb[y_all == 1, 0], emb[y_all == 1, 1], s=22, color=CASE, marker="D", edgecolors=SURFACE,
                linewidths=0.6, label="CHD/MI")
for g in ("never", "former", "current"):
    mk = smoke == g
    cx, cy = np.median(emb[mk], axis=0)
    axes[1].text(cx, cy, f"{g}\nsmokers", ha="center", va="center", fontsize=15, fontweight="bold", color=INK,
                 bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
axes[1].legend(loc="lower left", markerscale=2, fontsize=14)
axes[1].set_title("Observed CHD/MI")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.subplots_adjust(wspace=0.05)
save(fig, "15_knn_neighbourhoods")
print("Written to", OUT.relative_to(ROOT))
