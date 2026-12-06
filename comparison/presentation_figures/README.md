# Presentation figures

Clean versions for the slides: one message per figure, large text, no subtitles or footnotes.
Models: the best four by mean ROC-AUC on M3 (logistic regression, elastic net, k-NN, SVM).
PNG for the slides, PDF for Overleaf. Re-create with `python comparison/presentation_figures.py`.
The detailed figures with all numbers are in `comparison/figures/`.

| Figure | Message |
|---|---|
| **Data and preprocessing** | |
| `01_cohort` | 5,538 adults analysed, 412 (7.4%) with CHD/MI |
| `02_data_cleaning` | invalid values (text, “refused”, out of range) set to missing using the codebook |
| `03_missing_values` | only income has many missing values → median + missing indicator |
| `04_log_transformation` | NLR and hs-CRP are strongly skewed; the log makes them symmetric |
| `05_markers_by_outcome` | NLR is higher in people with CHD/MI, hs-CRP barely differs |
| `06_class_imbalance` | reweighting/resampling doesn’t help the AUC but triples the Brier score |
| `07_single_split_vs_nested_cv` | one 80/20 split gives 0.80–0.92 by chance → repeated nested CV |
| **Results** | |
| `08_odds_ratios` | NLR stays associated after adjustment (OR 1.20), hs-CRP doesn’t (0.96) |
| `09_discrimination_by_feature_set` | discrimination comes from the risk factors, not the markers |
| `10_model_performance` | all four models discriminate equally well (AUC 0.863–0.867) |
| `11_marker_gain` | adding the markers doesn’t improve discrimination |
| `12_calibration` | LR, elastic net and SVM are well calibrated; k-NN underestimates the highest risks |
| `13_variable_importance` | age, cholesterol and hypertension matter most; hs-CRP ranks last |
| `14_l1_feature_selection` | a data-driven 39-variable selection doesn’t beat our 13 variables |
| `15_knn_neighbourhoods` | k-NN map: high predicted risk sits where the cases are; the islands are the smoking groups |

Calibration curves and the k-NN map use out-of-fold predictions (5-fold CV) with the setting the
nested CV chose most often. All other numbers come from the repeated nested CV in `newagy/`.
