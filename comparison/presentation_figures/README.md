# Presentation figures

Figures for the slides and the report, for the four models we report (logistic regression,
random forest, k-NN, SVM). No titles or footnotes inside the figures (they go on the slide or in the caption);
multi-panel figures are labelled (a)–(d). PNG for slides, PDF for Overleaf.
Re-create with `python comparison/presentation_figures.py`.

Colours: one fixed colour per model (blue, aqua, violet, magenta; checked for colour-blind
separation), red vs. blue for CHD/MI vs. no CHD/MI, and a blue ramp for single-series data.

| Figure | Type | Message |
|---|---|---|
| **Data and preprocessing** | | |
| `01_cohort` | stacked bars | 11,933 → 5,538 participants, prevalence stays ~7.4% |
| `02_correlation_heatmap` | Spearman correlation matrix | NLR correlates with CHD/MI (0.12), hs-CRP doesn’t (0.02) but strongly with BMI (0.50) |
| `03_missing_values` | horizontal bars | only income has many missing values (12.7%) → median + missing indicator |
| `04_marker_distributions` | histograms + density | both markers are skewed; after the log they are symmetric and NLR is shifted in cases |
| `05_class_imbalance` | bars ± SD | rebalancing doesn’t change the AUC but triples the Brier score → no resampling |
| `06_single_split_variability` | histogram + density | one 80/20 split gives 0.80–0.92 by chance → repeated nested CV |
| **Results** | | |
| `07_odds_ratios` | forest plot | NLR OR 1.20 in every analysis; hs-CRP ≈ 1 after adjustment |
| `08_discrimination_by_feature_set` | bars ± SD | discrimination comes from age, sex and the risk factors, not the markers |
| `09_model_metrics` | grouped bars ± SD | the four models perform the same on every metric |
| `10_roc_curves` | ROC per outer fold + mean | AUC 0.859–0.867, stable across the 15 folds |
| `11_pr_curves` | PR per outer fold + mean | average precision ~0.34 vs. 0.074 by chance |
| `12_confusion_matrices` | confusion matrix (% of true class) | at the Youden threshold ~83% of cases and ~75% of non-cases are found |
| `13_calibration` | calibration curve | LR and SVM well calibrated; random forest and k-NN squeeze risks towards the average (k-NN most) |
| `14_marker_gain` | paired bars ± SD, Δ with 95% CI | adding NLR + hs-CRP doesn’t improve the AUC in any model |
| `15_l1_feature_selection` | paired bars ± SD, Δ with 95% CI | an L1 selection from 39 variables doesn’t beat our 13 |
| `16_shap_summary` | SHAP beeswarm per model | age, cholesterol, smoking, hypertension drive predictions; hs-CRP contributes least |
| `17_knn_map` | t-SNE map | k-NN risk follows the cases; neighbourhoods are split by smoking status |

Notes:
- Bars and error bars are the mean ± SD over the 15 outer test folds of the repeated nested CV; Δ intervals are the corrected 95% CIs from `newagy`.
- ROC, PR and calibration curves use the test-fold predictions of the same nested CV (recomputed here, AUCs identical to the pipeline).
- Confusion matrices: threshold chosen on the training folds (Youden), summed over the 15 test folds.
- SHAP: permutation explainer, 300 random participants, each model refitted on all data with its most frequently tuned setting. For race/ethnicity and smoking the colour has no order.
