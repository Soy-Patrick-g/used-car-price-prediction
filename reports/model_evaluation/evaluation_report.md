# Comprehensive Regression Model Evaluation

## Evaluation protocol

The harmonized dataset contains 12,720 passenger-car records. A fixed grouped 80/20 split produced 10,108 training and 2,612 holdout records; normalized vehicle names were kept in a single partition. Training metrics describe fit on training rows; holdout metrics describe generalization to held-out name groups. Grouped CV values are summarized from the prior five-fold experiments in the optimization and ensemble reports.

**Holdout limitation:** this split has already been consulted in earlier model comparisons and optimization. It is therefore a repeatedly used holdout, not an untouched final test set. Results below are diagnostic and should not be presented as an unbiased final estimate.

## Metric definitions

- **MAE:** \(n^{-1}\sum_i |y_i-\hat y_i|\). Mean absolute price error in INR; directly interpretable as typical miss magnitude and less dominated by extreme errors than squared losses.
- **MSE:** \(n^{-1}\sum_i(y_i-\hat y_i)^2\). Average squared error in INR²; penalizes large misses strongly, but its scale is less intuitive.
- **RMSE:** \(\sqrt{MSE}\). Error scale in INR, with extra weight on expensive misses; useful when large valuation mistakes are commercially costly.
- **R²:** \(1-\sum_i(y_i-\hat y_i)^2/\sum_i(y_i-\bar y)^2\). Fraction of target variation explained relative to the mean baseline; can be negative and does not express currency error.
- **MAPE:** \(100n^{-1}\sum_i|y_i-\hat y_i|/|y_i|\). Relative error percentage; unstable at zero/near-zero prices. Actual holdout prices are positive, and no zero targets were removed; still interpret MAPE cautiously for low-price vehicles.

## Holdout metric comparison

| Model | MAE (INR) | MSE (INR²) | RMSE (INR) | R² | MAPE (%) | Train MAE | Train R² | Test−train MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Weighted Ensemble (inverse-CV-MAE) | 278,247 | 756,006,574,942 | 869,486 | 0.444 | 41.44 | 251,707 | 0.508 | 26,540 |
| Gradient Boosting Regressor | 280,762 | 818,286,416,492 | 904,592 | 0.398 | 42.67 | 271,334 | 0.370 | 9,428 |
| Extra Trees Regressor | 282,068 | 751,222,381,056 | 866,731 | 0.448 | 39.88 | 235,434 | 0.578 | 46,634 |
| Original selected Gradient Boosting | 285,033 | 860,507,160,156 | 927,635 | 0.367 | 39.98 | 274,611 | 0.353 | 10,422 |
| Random Forest Regressor | 288,384 | 766,327,760,036 | 875,401 | 0.437 | 43.54 | 270,437 | 0.506 | 17,947 |
| Ridge Regression | 345,733 | 859,694,163,916 | 927,197 | 0.368 | 75.31 | 366,735 | 0.329 | -21,002 |
| Lasso Regression | 347,561 | 812,174,464,444 | 901,207 | 0.403 | 75.92 | 366,945 | 0.348 | -19,384 |

These metrics answer different questions: select using a predeclared currency loss such as MAE, inspect RMSE for tail-cost sensitivity, and report R² only as complementary variance context. MSE is the square of RMSE, so their rankings coincide.

## Validation and stability

Grouped five-fold CV is available in the prior artifacts. Tuned Gradient Boosting has CV MAE ₹279,198 ± ₹32,471 across folds; the inverse-CV-MAE weighted ensemble has ₹279,716 ± ₹25,432. Mean folds are close relative to their dispersion, so the 0.19% difference does not establish a reliable ensemble gain. Fold standard deviation is descriptive stability, not a confidence interval because fold training sets overlap.

The paired cluster bootstrap over normalized vehicle-name groups on holdout absolute-error differences (ensemble minus Gradient Boosting) estimates a mean difference of ₹-2,515, with 95% interval ₹-11,715 to ₹6,900 and two-sided tail probability 0.601. Because the interval spans zero, there is no evidence of a statistically distinguishable MAE difference on this holdout. This cluster-resampled interval is conditional on the reused holdout and does not quantify shift across sources or time.

## Residual diagnostics

Residual is prediction minus actual: positive values indicate overprediction; negative values indicate underprediction. The per-model predicted-versus-actual plots include the identity line, and residual-versus-predicted plots include the zero line.

| Model | Mean residual (INR) | Spearman(prediction, |residual|) | Spearman p | Breusch–Pagan LM | BP p |
|---|---:|---:|---:|---:|---:|
| Weighted Ensemble (inverse-CV-MAE) | -62,445 | 0.534 | 3.8e-192 | 73.54 | 1.7e-17 |
| Gradient Boosting Regressor | -106,043 | 0.460 | 4e-137 | 72.74 | 2.5e-17 |
| Extra Trees Regressor | -57,271 | 0.563 | 6.6e-218 | 75.39 | 6.7e-18 |
| Original selected Gradient Boosting | -128,535 | 0.539 | 1.9e-196 | 69.57 | 1.2e-16 |
| Random Forest Regressor | -22,094 | 0.558 | 1.4e-213 | 83.52 | 1.2e-19 |
| Ridge Regression | -73,286 | 0.356 | 7.3e-79 | 65.00 | 1.1e-15 |
| Lasso Regression | -38,193 | 0.364 | 8.1e-83 | 69.21 | 1.4e-16 |

All models have negative mean residuals, indicating net underprediction on this holdout. The weighted ensemble averages −₹62,445; tuned Gradient Boosting averages −₹106,043. All Breusch–Pagan-style p-values are below 0.001 and rank correlations between predicted price and absolute residual are positive, indicating error variance grows with predicted price. With a large sample, these tests are sensitive; residual plots and price-band results are the practical evidence. Consider log-target or quantile/heteroscedastic models and prediction intervals, but revalidate after any changes.

## Performance by price range

The holdout is divided into actual-price terciles. Positive signed error means overprediction; negative means underprediction.

| Model | Price band (INR) | Rows | MAE (INR) | Mean signed error (INR) | MAPE (%) |
|---|---|---:|---:|---:|---:|
| Ridge Regression | (33982.999, 300000.0] | 924 | 199,442 | 10,474 | 139.2 |
| Ridge Regression | (300000.0, 600000.0] | 834 | 204,182 | 144,623 | 47.0 |
| Ridge Regression | (600000.0, 22000000.0] | 854 | 642,250 | -376,718 | 33.8 |
| Lasso Regression | (33982.999, 300000.0] | 924 | 199,017 | 4,469 | 136.6 |
| Lasso Regression | (300000.0, 600000.0] | 834 | 210,962 | 137,733 | 48.1 |
| Lasso Regression | (600000.0, 22000000.0] | 854 | 641,680 | -256,158 | 37.4 |
| Random Forest Regressor | (33982.999, 300000.0] | 924 | 95,898 | 82,140 | 61.5 |
| Random Forest Regressor | (300000.0, 600000.0] | 834 | 120,561 | 48,813 | 27.0 |
| Random Forest Regressor | (600000.0, 22000000.0] | 854 | 660,540 | -204,118 | 40.2 |
| Extra Trees Regressor | (33982.999, 300000.0] | 924 | 84,492 | 66,792 | 54.2 |
| Extra Trees Regressor | (300000.0, 600000.0] | 834 | 109,418 | 20,151 | 24.4 |
| Extra Trees Regressor | (600000.0, 22000000.0] | 854 | 664,446 | -267,113 | 39.5 |
| Gradient Boosting Regressor | (33982.999, 300000.0] | 924 | 98,026 | 91,198 | 68.2 |
| Gradient Boosting Regressor | (300000.0, 600000.0] | 834 | 98,523 | 24,917 | 22.3 |
| Gradient Boosting Regressor | (600000.0, 22000000.0] | 854 | 656,449 | -447,344 | 35.0 |
| Weighted Ensemble (inverse-CV-MAE) | (33982.999, 300000.0] | 924 | 91,886 | 80,115 | 60.8 |
| Weighted Ensemble (inverse-CV-MAE) | (300000.0, 600000.0] | 834 | 108,117 | 31,114 | 24.2 |
| Weighted Ensemble (inverse-CV-MAE) | (600000.0, 22000000.0] | 854 | 646,030 | -308,060 | 37.3 |
| Original selected Gradient Boosting | (33982.999, 300000.0] | 924 | 90,850 | 74,941 | 59.9 |
| Original selected Gradient Boosting | (300000.0, 600000.0] | 834 | 107,578 | 34,981 | 24.4 |
| Original selected Gradient Boosting | (600000.0, 22000000.0] | 854 | 668,433 | -508,375 | 33.6 |

## Recommendation

Retain tuned Gradient Boosting as the primary candidate because it remains marginally best by grouped-CV MAE. The weighted ensemble is a plausible alternative where lower holdout RMSE or the observed holdout MAE matters, but its extra inference cost and negligible CV disadvantage do not establish a robust win. Do not claim statistical superiority based on one repeatedly used holdout.

Before final publication or deployment, reserve a new source-held-out/time-later test dataset that has not been used in any experiment, rerun nested grouped CV for model/ensemble selection, and report bootstrap uncertainty on that untouched final test. Also review price-band residuals, expensive-car underprediction, and variance diagnostics before choosing a business loss.

## Figures and data files

- `test_metrics.csv`: test metrics, training metrics, signed bias, heteroscedasticity statistics.
- `performance_by_price_band.csv`: groupwise error results.
- `holdout_predictions_residuals.csv`: row-level predictions and residuals.
- `evaluation_metadata.json`: split status, MAPE note, paired-bootstrap result.
- Per-model `*_predicted_actual.svg` and `*_residual_vs_predicted.svg` files.
