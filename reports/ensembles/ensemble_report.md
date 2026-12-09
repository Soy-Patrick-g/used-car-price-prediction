# Ensemble and Hybrid Regression Evaluation

## Methodology

The evaluation uses 10,108 training rows and a sealed 2,612-row holdout, grouped by normalized vehicle name with a fixed 80/20 GroupShuffleSplit. Five-fold GroupKFold on training data is shared by every individual and ensemble. All data-dependent preprocessing is inside each estimator pipeline.

Optimized base configurations were taken from the prior grouped-CV randomized search. Equal voting averages Gradient Boosting, Extra Trees, and Random Forest. The weighted model uses inverse grouped-CV-MAE coefficients fixed from the earlier training-only validation results; holdout predictions never determine weights. The hybrid averages Ridge and Gradient Boosting with validation-derived coefficients.

Stacking uses Ridge and Gradient Boosting as base learners. For each outer fold, its meta-training matrix is constructed from 3-fold GroupKFold predictions within that outer training partition, and the base models are refit on the outer training data to predict the outer validation fold. Final holdout stacking uses 5-fold grouped OOF predictions from the training partition only. Bagging wraps a decision tree in bootstrap aggregation; a compact four-setting grid selects estimators and sample fraction using the same grouped folds.

## Results

| Rank | Model | CV MAE (INR, mean ± SD) | Holdout MAE | Holdout RMSE | Holdout R² | CV fit/search (s) | Final fit (s) | Predict (ms/row) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Gradient Boosting Regressor | 279,198 ± 32,471 | 280,762 | 904,592 | 0.398 | 30.6 | 3.90 | 0.010 |
| 2 | Weighted Ensemble (inverse-CV-MAE) | 279,716 ± 25,432 | 278,247 | 869,486 | 0.444 | 233.9 | 36.04 | 0.101 |
| 3 | Voting Regressor (equal weights) | 279,850 ± 25,351 | 278,341 | 869,300 | 0.444 | 233.9 | 36.04 | 0.104 |
| 4 | Extra Trees Regressor | 285,791 ± 25,116 | 282,068 | 866,731 | 0.448 | 177.6 | 27.67 | 0.072 |
| 5 | Random Forest Regressor | 292,299 ± 22,324 | 288,384 | 875,401 | 0.437 | 25.8 | 4.47 | 0.027 |
| 6 | Bagging Regressor | 298,357 ± 24,202 | 295,789 | 905,311 | 0.397 | 90.4 | 6.00 | 0.022 |
| 7 | Hybrid (Ridge + Gradient Boosting) | 298,612 ± 27,714 | 293,562 | 902,175 | 0.402 | 31.3 | 4.01 | 0.017 |
| 8 | Stacking (Ridge meta-regressor) | 311,415 ± 21,568 | 312,622 | 868,364 | 0.446 | 39.2 | 17.84 | 0.018 |
| 9 | Ridge Regression | 361,019 ± 21,229 | 345,733 | 927,197 | 0.368 | 0.8 | 0.11 | 0.009 |

Best individual: **Gradient Boosting**, CV MAE ₹279,198. Best ensemble by CV MAE: **Weighted Ensemble (inverse-CV-MAE)**, CV MAE ₹279,716. Its CV change versus Gradient Boosting is -0.19%. Compare the holdout MAE and uncertainty before adopting the ensemble.

## Theoretical rationale and risk

- **Voting:** averages independent model predictions, reducing idiosyncratic errors when errors are imperfectly correlated; can underperform when a weaker model adds noise.
- **Bagging:** trains trees on bootstrap samples and averages them, primarily reducing variance; it increases fit and storage cost and does not remove systematic bias.
- **Boosting:** sequentially adds trees to correct residual structure; it can model nonlinear depreciation but may overfit if depth, rounds, or learning rate are poorly controlled. The tuned Gradient Boosting model is the boosting comparator.
- **Stacking:** learns a meta-regressor from out-of-fold base predictions; nested group-aware OOF prevents leakage, though a small meta-feature table can still overfit and adds substantial training cost.
- **Validation-weighted averaging:** weights are derived from prior grouped-CV MAE only; using the holdout to tune them would leak test information. Inverse-MAE weights are simple, stable, and not guaranteed optimal.
- **Hybrid linear/nonlinear:** combines Ridge's smooth global trends with Gradient Boosting's nonlinear corrections; gains depend on residual complementarity.

## Caveats

The tree and linear hyperparameters were selected in a prior search on the same training CV regime, so this comparison is a development estimate rather than fully nested model-selection validation. Bagging's grid is intentionally small. Ensemble superiority requires a reproducible CV gain and no concerning holdout regression; a single split is not definitive. Source-held-out or temporal data would better estimate deployment performance.

## Files

- `ensemble_comparison.csv`: individual and ensemble CV/holdout metrics and timing.
- `bagging_grid_scores.csv`: evaluated bagging configurations.
- `ensemble_metadata.json`: split, OOF, weights, and selected configurations.
- `best_ensemble.joblib`: separately saved best ensemble candidate; the app model is unchanged.
- `fig01_ensemble_mae.svg`: vector comparison figure.
