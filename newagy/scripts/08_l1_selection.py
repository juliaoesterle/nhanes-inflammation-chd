"""
Step 08: L1 feature selection (Petya's approach) for all six algorithms.

Pipeline per outer training fold:
    preprocessing (median + income indicator, scaling, one-hot; as in step 04)
    -> SelectFromModel(L1 logistic regression)      keeps the columns with a non-zero coefficient
    -> classifier (LR, EN, DT, kNN, SVM, RF)
The strength of the selection (C of the L1 model) is tuned in the inner CV together with the
classifier's own grid, so the selection is part of the model and never sees the test fold.

Candidate pools (from config.S3_CANDIDATE_POOL, already screened for treatment and leakage):
    S3sel          all 39 variables, incl. log NLR and log hs-CRP
    S3sel-markers  the same pool without the two markers
Same 15 outer folds as step 04, so every comparison is paired:
    S3sel vs M3                    does the data-driven selection beat the literature set?
    S3sel - S3sel-markers          do the markers add anything beyond the selected variables?
    selection frequency            how often does each variable survive the selection?

    python scripts/08_l1_selection.py           # about 1-2 hours
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "modules"))

import config as cfg
from evaluation import all_metrics, bonferroni, corrected_ttest, outer_folds
from models import fit_tuned, make_model
from pipeline_factory import make_preprocessor

POOLS = {
    "S3sel": list(cfg.S3_CANDIDATE_POOL),
    "S3sel-markers": [v for v in cfg.S3_CANDIDATE_POOL if v not in cfg.PRIMARY_EXPOSURES],
}
SELECTOR_C = [0.01, 0.1, 1.0]      # strong -> weak selection (Petya's grid without the extremes)
COST = {"RF": 6, "SVM": 4, "kNN": 2, "EN": 1, "DT": 1, "LR": 0}


def original_name(col):
    for v in cfg.CATEGORICAL_VARS:
        if col.startswith(v + "_"):
            return v
    return col[: -len("_missing")] if col.endswith("_missing") else col


def make_selection_pipeline(features, algo, class_weight=None):
    clf, grid = make_model(algo, class_weight)
    selector = SelectFromModel(LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.1,
                                                  max_iter=5_000, random_state=cfg.RANDOM_SEED))
    steps = make_preprocessor(features, drop_first=(algo == "LR")) + [("select", selector), ("clf", clf)]
    grid = {**grid, "select__estimator__C": SELECTOR_C}
    return Pipeline(steps), grid


def task(df, rep, fold, tr, te, algo, pool, class_weight):
    warnings.filterwarnings("ignore")
    feats = POOLS[pool]
    y = df[cfg.PRIMARY_OUTCOME].astype(int).to_numpy()
    X = df[feats]
    seed = cfg.RANDOM_SEED + 100 * rep + fold
    t0 = time.time()
    pipe, grid = make_selection_pipeline(feats, algo, class_weight)
    est, best = fit_tuned(pipe, grid, X.iloc[tr], y[tr], seed=seed)
    p_te = est.predict_proba(X.iloc[te])[:, 1]
    p_tr = est.predict_proba(X.iloc[tr])[:, 1]
    sel = est.named_steps["select"]
    kept = sorted({original_name(c) for c in sel.feature_names_in_[sel.get_support()]})
    return {"repeat": rep, "fold": fold, "algo": algo, "fs": pool,
            **all_metrics(y[te], p_te, base_rate=y[tr].mean()),
            "auc_train": roc_auc_score(y[tr], p_tr),
            "n_selected": len(kept), "selected": "|".join(kept),
            "best_params": json.dumps({k.replace("clf__", ""): v for k, v in best.items()}, default=str),
            "fit_seconds": time.time() - t0}


def paired_test(a, b):
    a = a.set_index(["repeat", "fold"]).sort_index()
    b = b.set_index(["repeat", "fold"]).sort_index()
    return corrected_ttest((a["auc"] - b["auc"]).to_numpy())


def main():
    df = pd.read_parquet(cfg.ANALYSIS_SAMPLE_PARQUET)
    imbalance = json.load(open(cfg.DECISIONS_DIR / "imbalance.json"))["decision"]
    class_weight = "balanced" if imbalance == "class_weight" else None

    folds = outer_folds(df[cfg.PRIMARY_OUTCOME].astype(int), cfg.N_OUTER_REPEATS)
    tasks = [(rep, fold, tr, te, a, pool) for a in cfg.ALGORITHMS for pool in POOLS
             for rep, fold, tr, te in folds]
    tasks.sort(key=lambda t: -COST[t[4]])
    print(f"{len(tasks)} tasks, class_weight = {class_weight}", flush=True)

    t0 = time.time()
    res = Parallel(n_jobs=cfg.N_JOBS, verbose=5)(delayed(task)(df, *t, class_weight) for t in tasks)
    print(f"L1-selection nested CV finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    fm = pd.DataFrame(res)
    fm.to_csv(cfg.CV_DIR / "fold_metrics_l1_selection.csv", index=False)

    # performance
    perf = (fm.groupby(["algo", "fs"])[["auc", "pr_auc", "brier", "scaled_brier", "cal_slope",
                                       "auc_train", "n_selected"]].mean().reset_index())
    perf["auc_sd"] = fm.groupby(["algo", "fs"])["auc"].std().to_numpy()
    perf["overfit_gap"] = perf["auc_train"] - perf["auc"]
    perf.to_csv(cfg.TABLES_DIR / "l1sel_performance.csv", index=False)

    # paired comparisons on the same outer folds
    m = pd.read_csv(cfg.CV_DIR / "fold_metrics.csv")
    rows = []
    for algo in cfg.ALGORITHMS:
        s = fm[(fm.algo == algo) & (fm.fs == "S3sel")]
        s0 = fm[(fm.algo == algo) & (fm.fs == "S3sel-markers")]
        m3 = m[(m.algo == algo) & (m.fs == "M3")]
        for comparison, a, b in (("S3sel vs M3", s, m3), ("marker gain within S3sel", s, s0)):
            t = paired_test(a, b)
            rows.append({"algo": algo, "comparison": comparison, "auc_a": a.auc.mean(), "auc_b": b.auc.mean(),
                         "delta_auc": t["mean"], "lo": t["lo"], "hi": t["hi"], "p": t["p"]})
    comp = pd.DataFrame(rows)
    comp["p_bonferroni"] = comp.groupby("comparison")["p"].transform(lambda p: bonferroni(p.to_numpy()))
    comp.to_csv(cfg.TABLES_DIR / "l1sel_comparisons.csv", index=False)

    # how often each variable survives the selection (per algorithm, pool with markers)
    s = fm[fm.fs == "S3sel"]
    freq = pd.DataFrame({algo: pd.Series([v for x in g["selected"] for v in x.split("|")]).value_counts() / len(g)
                         for algo, g in s.groupby("algo")}).reindex(POOLS["S3sel"]).fillna(0)
    freq = freq[cfg.ALGORITHMS]
    freq.loc[freq.mean(axis=1).sort_values(ascending=False).index].to_csv(
        cfg.TABLES_DIR / "l1sel_selection_frequency.csv", index_label="variable")

    pd.set_option("display.width", 160)
    print(perf.round(4).to_string(index=False))
    print(comp.round(4).to_string(index=False))
    print(freq.loc[cfg.PRIMARY_EXPOSURES].round(2).to_string())


if __name__ == "__main__":
    main()
