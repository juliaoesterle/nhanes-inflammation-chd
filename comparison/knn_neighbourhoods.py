"""
Visual check of the k-NN model: which neighbourhoods does it see, and are its risks right?

k-NN does not form clusters itself; it predicts a person's risk as the (distance-weighted) share of
cases among the k nearest people in the scaled M3 feature space. This script shows that space:

  A  t-SNE map of the k-NN feature space (Manhattan distance, as chosen by the tuning),
     coloured by each person's out-of-fold predicted risk
  B  the same map with the observed CHD/MI cases highlighted
  C  calibration by decile: mean predicted risk vs. observed share of cases (out of fold)

Model: the setting chosen most often in the nested CV (k = 400, Manhattan, distance weights).
Predictions are out of fold (stratified 5-fold CV), so nobody is predicted by a model that saw them.
t-SNE is only for the picture: it keeps local neighbourhoods but distances between groups and
the size of groups on the map mean nothing.

    python comparison/knn_neighbourhoods.py      # ~1 min; needs newagy/data (run newagy first)
Output: comparison/figures/knn/knn_neighbourhoods.png / .pdf
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "newagy"), str(ROOT / "newagy" / "modules")]
import config as cfg  # noqa: E402
from evaluation import calibration_intercept_slope  # noqa: E402
from pipeline_factory import make_preprocessor  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures" / "knn"
OUT.mkdir(parents=True, exist_ok=True)
K, P, WEIGHTS = 400, 1, "distance"

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#1a1a1a", "#4a4a4a", "#8a8a8a", "#e4e4e0"
CASE, NONCASE = "#eb6834", "#c9c9c4"
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#e3eefc", "#86b6ef", "#2a78d6", "#104281"])
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": "#b8b8b0", "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "font.size": 9, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_parquet(cfg.ANALYSIS_SAMPLE_PARQUET)
feats = cfg.FEATURE_SETS["M3"]
X, y = df[feats], df[cfg.PRIMARY_OUTCOME].astype(int).to_numpy()

pre = make_preprocessor(feats, drop_first=False)
pipe = Pipeline(pre + [("clf", KNeighborsClassifier(n_neighbors=K, p=P, weights=WEIGHTS))])
cv = StratifiedKFold(5, shuffle=True, random_state=cfg.RANDOM_SEED)
risk = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
auc = roc_auc_score(y, risk)
_, slope = calibration_intercept_slope(y.astype(float), risk)

# the space k-NN measures distances in (preprocessing fitted on everyone: picture only)
Z = Pipeline(make_preprocessor(feats, drop_first=False)).fit_transform(X, y).to_numpy(float)
emb = TSNE(n_components=2, metric="manhattan", perplexity=50, init="pca",
           random_state=cfg.RANDOM_SEED).fit_transform(Z)

fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1, 1, 0.9]})
order = np.argsort(risk)                       # high risk drawn last, on top
ax = axes[0]
sc = ax.scatter(emb[order, 0], emb[order, 1], c=risk[order], cmap=SEQ, vmin=0, vmax=np.quantile(risk, 0.99),
                s=6, linewidths=0)
cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, location="left")
cb.set_label("Predicted risk of CHD/MI (out of fold)", color=INK2)
cb.outline.set_visible(False)
ax.set_title("A  k-NN feature space, coloured by predicted risk", loc="left")

ax = axes[1]
ax.scatter(emb[y == 0, 0], emb[y == 0, 1], s=5, color=NONCASE, linewidths=0, label=f"No CHD/MI (n = {(y == 0).sum():,})")
ax.scatter(emb[y == 1, 0], emb[y == 1, 1], s=14, color=CASE, marker="D", edgecolors=SURFACE, linewidths=0.5,
           label=f"CHD/MI (n = {(y == 1).sum():,})")
ax.legend(loc="lower left", fontsize=8, frameon=True, facecolor=SURFACE, edgecolor="none", markerscale=1.5)
ax.set_title("B  Same map, observed CHD/MI cases", loc="left")
# the islands are the smoking groups: a one-hot category moves a person by 2 units in Manhattan distance,
# more than most continuous variables (1 SD = 1 unit), so the categories split the space
smoke = np.array([str(v) for v in df["smoking"].tolist()])
for g in ("never", "former", "current"):
    m = smoke == g
    cx, cy = np.median(emb[m], axis=0)
    axes[1].text(cx, cy, f"{g} smokers\n{y[m].mean():.0%} with CHD/MI", ha="center", va="center", fontsize=8,
                 color=INK, fontweight="bold", bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=1.5))
for ax in axes[:2]:
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")

ax = axes[2]
dec = pd.DataFrame({"risk": risk, "y": y}).assign(bin=lambda d: pd.qcut(d.risk, 10, labels=False, duplicates="drop"))
cal = dec.groupby("bin").agg(pred=("risk", "mean"), obs=("y", "mean"), n=("y", "size"))
se = np.sqrt(cal.obs * (1 - cal.obs) / cal.n)
lim = max(cal.pred.max(), (cal.obs + 1.96 * se).max()) * 1.08
ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls="--")
ax.text(lim * 0.97, lim * 0.86, "perfect\ncalibration", color=MUTED, fontsize=8, ha="right", va="top")
ax.errorbar(cal.pred, cal.obs, yerr=1.96 * se, fmt="o-", color="#2a78d6", ecolor="#2a78d6", lw=2, ms=7,
            elinewidth=1.5, capsize=0, markeredgecolor=SURFACE)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.grid(color=GRID, lw=0.8)
ax.set_xlabel("Mean predicted risk (decile of predicted risk)")
ax.set_ylabel("Observed share with CHD/MI (95% CI)")
ax.set_title("C  Are the predicted risks right?", loc="left")
ax.text(0.97, 0.04, f"ROC-AUC {auc:.3f} · calibration slope {slope:.2f}\n"
        "slope > 1: risks squeezed towards the average\n(highest decile predicted too low)",
        transform=ax.transAxes, va="bottom", ha="right", fontsize=8, color=INK2)

fig.text(0.01, -0.04, f"k-NN on M3 (k = {K}, Manhattan distance, distance weights: the setting chosen most often in "
         "the nested CV), n = 5,538. Risks are out of fold (stratified 5-fold CV). t-SNE keeps local neighbourhoods "
         "only;\ndistances between groups and group sizes on the map have no meaning. k-NN does not form clusters: "
         "each person's risk is the weighted share of cases among their 400 nearest neighbours.\n"
         "The islands are the smoking groups: one-hot categories weigh heavily in the Manhattan distance, so k-NN "
         "mostly compares people within the same smoking group.",
         fontsize=8, color=INK2)
fig.subplots_adjust(wspace=0.22)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"knn_neighbourhoods.{ext}", dpi=200, bbox_inches="tight")
print(f"AUC {auc:.4f}, calibration slope {slope:.2f}; written to {OUT.relative_to(ROOT)}")
print(cal.round(4).to_string())
