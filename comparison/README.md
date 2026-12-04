# Results overview: all models side by side

State: rerun of the whole analysis on 2 December 2026 with the agreed setup (Marco's `newagy/`
pipeline and Petya's notebook of 1 December). Re-create everything with:

```bash
cd newagy && python run_all.py && cd ..         # ~50 min (nested CV: steps 04 and 08)
python comparison/compare_models.py             # tables + figures in comparison/
```

[`compare_models.py`](compare_models.py) only **reads** results; nothing is refitted. If a table or
notebook output is missing, it stops with an error instead of plotting old numbers.

| Source | What | Evaluation |
|---|---|---|
| `newagy/results/` (shared pipeline) | association analysis, design experiments E1–E4, six algorithms: logistic regression, elastic net, decision tree, k-NN, SVM (RBF), random forest; step 08: Petya's L1 feature selection for all six | repeated nested CV, 5 × 3 outer folds, 5 inner folds |
| `notebooks/Peti/` (Petya) | Lasso and Ridge on M0–M3, L1 feature selection on the S3 pool | fixed 80/20 split of `prepare_data.py`, bootstrap CI |

**The agreed setup:**
- **Sample:** 5,538 adults aged 20 or older with NLR and hs-CRP measured, 412 of them with CHD/MI (7.4%).
- **Missing data:** median imputation plus a missing indicator for income (E1). Imputation and scaling are fitted inside the CV folds.
- **Features:** the literature set M2/M3 (E2).
- **Class imbalance:** no resampling (E3). Only the SVM uses balanced class weights, followed by Platt scaling.
- **Evaluation:** repeated nested CV instead of a single split (E4), with Nadeau–Bengio corrected tests and Bonferroni correction across the six algorithms.

Tables: [`performance_nested_cv.csv`](performance_nested_cv.csv), [`marker_gain.csv`](marker_gain.csv),
[`odds_ratios.csv`](odds_ratios.csv) (all six algorithms).

Figures as PNG, and as PDF for Overleaf, in two versions with the same colours and file names:
- [`figures/best_four_models/`](figures/best_four_models/): **the set we report** (shown below). It contains the four algorithms with the highest mean ROC-AUC on M3: SVM 0.867, elastic net 0.863, k-NN 0.863 and logistic regression 0.863. The random forest (0.859) and the decision tree (0.805) are left out. Bonferroni p-values are still corrected over all algorithms.
- [`figures/all_six_models/`](figures/all_six_models/): the same figures with all six algorithms (appendix).

Figures 1, 3b and 5 don't depend on the algorithm set, so they are the same in both folders.

## Main results

| Question | Answer |
|---|---|
| H1a: is NLR associated with CHD/MI beyond the risk factors? | **Yes.** OR 1.20 per SD of log NLR (1.07–1.34), p = 0.002 |
| H1b: is hs-CRP associated with CHD/MI beyond the risk factors? | **No.** OR 0.96 (0.84–1.08), p = 0.48. The crude association disappears after adjusting for BMI |
| H1c: do the markers improve discrimination? | **No.** Logistic regression ΔAUC +0.0013 (−0.0009 to +0.0035). All 8 models include 0 |
| Does any algorithm beat logistic regression? | **No.** SVM +0.004 (p_Bonf = 0.74). The decision tree is significantly worse (−0.058) |
| Does L1 selection from the 39-variable pool beat the literature set? | **No.** At most +0.007 (elastic net), no difference significant, and the markers add nothing within the pool either (≤ +0.003) |

## 1. Association (H1a, H1b)

![Odds ratios](figures/best_four_models/1_association_odds_ratios.png)

NLR stays above 1 in every model and every sensitivity analysis: OR 1.14–1.21, all p < 0.025. hs-CRP
is borderline after adjusting for age and sex only (OR 1.11, p = 0.066) and around 1 everywhere after
that.

## 2. Do the markers improve discrimination? (H1c)

![Marker gain](figures/best_four_models/2_marker_gain_delta_auc.png)

| Model | AUC M2 | AUC M3 | ΔAUC (95% CI) | Evaluation |
|---|---:|---:|---|---|
| Logistic regression | 0.862 | 0.863 | +0.0013 (−0.0009 to +0.0035) | nested CV |
| Elastic net | 0.862 | 0.863 | +0.0015 (−0.0008 to +0.0038) | nested CV |
| Decision tree | 0.808 | 0.805 | −0.0032 (−0.0125 to +0.0061) | nested CV |
| k-NN | 0.859 | 0.863 | +0.0039 (−0.0067 to +0.0144) | nested CV |
| SVM (RBF) | 0.867 | 0.867 | +0.0003 (−0.0025 to +0.0030) | nested CV |
| Random forest | 0.856 | 0.859 | +0.0024 (−0.0055 to +0.0103) | nested CV |
| Lasso (Petya) | 0.872 | 0.875 | +0.0027 (−0.0021 to +0.0080) | fixed split |
| Ridge (Petya) | 0.881 | 0.884 | +0.0034 (−0.0015 to +0.0084) | fixed split |

- **No gain anywhere:** every interval includes 0, and all Bonferroni p-values are 1.00.
- **A relevant gain (ΔAUC ≥ 0.01) is excluded** for logistic regression, elastic net, SVM and the decision tree. For k-NN and the random forest the upper limit reaches about 0.01, so those two can't rule it out.
- **Petya's numbers are higher overall:** her test AUCs come from one 909-person test split, which happens to be "easy". E4 shows a single split can give anywhere from 0.80 to 0.92. Compare her ΔAUC with the others, not her absolute AUCs.

## 3. Performance by feature set

![Performance by feature set](figures/best_four_models/3_performance_by_feature_set.png)

![Logistic regression feature sets](figures/best_four_models/3b_logistic_regression_feature_sets.png)

| Model (M3) | ROC-AUC (95% CI) | PR-AUC | Brier | Calibration slope |
|---|---|---:|---:|---:|
| Logistic regression | 0.863 (0.841–0.885) | 0.342 | 0.0576 | 0.96 |
| Elastic net | 0.863 (0.841–0.885) | 0.341 | 0.0575 | 1.01 |
| Decision tree | 0.805 (0.780–0.831) | 0.246 | 0.0611 | 0.84 |
| k-NN | 0.863 (0.843–0.882) | 0.338 | 0.0593 | 1.45 |
| SVM (RBF) | 0.867 (0.845–0.889) | 0.345 | 0.0574 | 0.99 |
| Random forest | 0.859 (0.838–0.879) | 0.334 | 0.0578 | 1.17 |

- **What drives discrimination:** almost all of it comes from age and sex (0.80) and the established risk factors (0.86). The markers alone reach 0.63, all of it from NLR; hs-CRP alone is at chance (0.51).
- **Calibration:**
  - Logistic regression, elastic net and the SVM are well calibrated.
  - k-NN and the random forest squeeze their predictions towards the average (slope > 1).
  - The decision tree is overfitted.
- **Logistic regression at the Youden threshold, M3:**
  - Sensitivity 82.7%, specificity 75.0%.
  - Positive predictive value (PPV) 21%, negative predictive value (NPV) 98%.
  - M2 gives practically the same.

## 4. Algorithms compared with logistic regression

![Algorithms vs LR](figures/best_four_models/4_algorithms_vs_logistic_regression.png)

By the decision rule, logistic regression stays the final model: no algorithm is significantly better. The decision tree is significantly
worse: −0.058, p_Bonf = 0.002.

## 5. Design experiments (E1–E4)

![Design experiments](figures/best_four_models/5_design_experiments.png)

- **E1, missing data:** all three options give the same AUC on the same test people (0.866–0.867), so median + indicator keeps 975 more people (70 cases).
- **E2, feature selection:**
  - The lasso on all raw columns reaches 0.923, but only through leakage: 35% of its top 20 variables are treatment or consequences of the disease.
  - The screened pool S3 gains +0.008 (−0.005 to +0.020), which isn't clearly better, so we keep the literature set.
  - **Petya's L1 selection on S3 agrees:** CV AUC 0.862 with an L1 classifier and 0.863 with L2, the same as M3. Her test AUC of 0.896 comes from the easy split again.
- **E3, class imbalance:** weighting and resampling don't change the AUC (±0.005), but they inflate predicted risk and the Brier score (0.058 → 0.09–0.17).
- **E4, evaluation design:** across 200 random 80/20 splits, the test AUC ranges from 0.80 to 0.92, and 30% of splits show a *negative* marker gain. That's why we use repeated nested CV.

## 6. Which variables matter?

![Permutation importance](figures/best_four_models/6_permutation_importance_ranks.png)

- **Top three:** age, total cholesterol and hypertension in every model. Cholesterol ranks high because of the treatment effect: cases take lipid-lowering medication and have lower cholesterol.
- **NLR** ranks 6th to 9th of 13.
- **hs-CRP** ranks last in five of six models.

## 7. L1 feature selection for all six algorithms

Petya's L1 selection, applied to every algorithm with the same 15 outer folds.
- **Selection inside the pipeline:** `SelectFromModel` on an L1 logistic regression runs before each classifier on the 39-variable S3 pool. The selection strength (C = 0.01, 0.1, 1) is tuned in the inner CV together with the classifier's own grid, so the test folds never influence which variables are kept.
- **Code and outputs:** `newagy/scripts/08_l1_selection.py`; tables `newagy/results/tables/l1sel_*.csv`.

![L1 selection](figures/best_four_models/7_l1_selection_all_models.png)

| Model | AUC M3 (literature) | AUC L1-selected pool | Δ vs M3 (95% CI) | Marker gain within the pool | Variables kept (of 39) |
|---|---:|---:|---|---|---:|
| Logistic regression | 0.863 | 0.869 | +0.006 (−0.005 to +0.017) | +0.001 (−0.003 to +0.005) | 33 |
| Elastic net | 0.863 | 0.870 | +0.007 (−0.003 to +0.016) | +0.001 (−0.002 to +0.004) | 37 |
| Decision tree | 0.805 | 0.800 | −0.005 (−0.029 to +0.018) | −0.000 (−0.002 to +0.002) | 17 |
| k-NN | 0.863 | 0.859 | −0.004 (−0.016 to +0.007) | +0.003 (−0.012 to +0.018) | 23 |
| SVM (RBF) | 0.867 | 0.869 | +0.002 (−0.009 to +0.013) | +0.001 (−0.005 to +0.007) | 32 |
| Random forest | 0.859 | 0.865 | +0.006 (−0.004 to +0.016) | −0.001 (−0.008 to +0.006) | 32 |

- **No significant gain over the literature set.** The extended pool gives at most +0.007 for the linear models, the SVM and the random forest, and is slightly worse for k-NN and the tree. All Bonferroni p ≥ 0.93. This is the same answer as E2.
- **The markers add nothing within the pool either.** The marker gain is ≤ +0.003, and every interval includes 0. So H1c doesn't depend on whether the baseline is the literature set or a data-driven one.
- **The selection is weak.** The tuning mostly picks C = 0.1 or 1, which keeps 32–37 of 39 variables. Only k-NN and the tree, which suffer from many weak features, choose strong selection (C = 0.01).
- **Why NLR and hs-CRP are kept:** they're kept in every fold for the four strong models, but that follows from the weak selection, not from importance. Their contribution to the AUC is about 0.001 (right panel). Don't present "the markers survived selection" as evidence for H1c.

![Selection frequency](figures/best_four_models/8_l1_selection_frequency.png)

## 8. k-NN: what the model sees

![k-NN neighbourhoods](figures/knn/knn_neighbourhoods.png)

[`knn_neighbourhoods.py`](knn_neighbourhoods.py) draws the space k-NN measures distances in (M3, the setting chosen most often in the nested CV: k = 400, Manhattan distance, distance weights) as a t-SNE map, with out-of-fold risks.
- **The risk follows the cases.** High predicted risk (A) sits where the observed cases are (B).
- **The islands are the smoking groups.** A one-hot category adds 2 units to the Manhattan distance, more than one SD of any continuous variable (1 unit), so k-NN mostly compares people within the same smoking group.
- **The risks are squeezed towards the average (C).** The top decile predicts 20% but observes 33%. This is the calibration slope > 1 from section 3: averaging over 400 neighbours pulls every risk towards 7.4%.
- k-NN doesn't form clusters itself. The map is only a picture: t-SNE keeps local neighbourhoods, but distances between islands and their sizes mean nothing.

## Read with care

- **What the outcome means:**
  - **Prevalent outcome:** NHANES is cross-sectional, so CHD/MI is a past diagnosis. These models *recognise* existing disease; they don't predict future events, and the markers may be raised because of the disease or its treatment.
  - **Self-reported:** the outcome relies on remembered diagnoses, so undiagnosed disease is missed.
- **Rerun differences:** compared with Marco's pushed results, 4 of 435 fold fits picked different hyperparameters: decision tree M2 and M2+CRP, random forest M2 and M2+CRP. This is most likely because inner-CV scores were nearly tied and the machines differ slightly. The largest effects:
  - random forest ΔAUC +0.0022 → +0.0024;
  - decision tree AUC M2 0.808 → 0.808 (+0.0002).

  No conclusion changes.
- **Earlier results removed:** the earlier per-person results (`notebooks/julia/results*`, `notebooks/marco/results`) used the old fixed split and were removed. Their write-ups are marked as superseded.
- **Petya's notebook doesn't run cleanly from top to bottom:** cells 50–56 use `train_s3` and `missing_summary` before they are defined, and her cells were run out of order. They are diagnostic cells only; all modelling cells run fine, and her saved tables were reproduced exactly.
