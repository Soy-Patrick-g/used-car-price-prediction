# Regression Model Comparison

## Experimental design

The comparison uses 12,720 passenger-car records, after excluding 85 motorcycle/scooter rows from the mixed 301-row source. Prices are in INR; the legacy source's lakh-scale target was converted to INR. All seven estimators use the same 80/20 grouped holdout (10,108 train; 2,612 test) and five-fold GroupKFold on training data, grouped by normalized vehicle name. Preprocessing is fit inside each model pipeline in every fold. The test split was not used to choose hyperparameters or rank the winner.

Simple Linear Regression uses vehicle age alone as an illustrative univariate baseline. The remaining models use the same engineered inputs and one-hot treatment for nominal variables. Target remains INR for all models. Hyperparameters are fixed in the source to keep this algorithm comparison bounded and reproducible; cross-validation estimates performance rather than tuning each model's parameter space.

## Comparison results

The table is ordered by mean grouped-CV MAE. Holdout metrics are reported for a final check. Timing separates five-fold CV, final training fit, and median of three batch predictions over the same holdout.

| Rank | Model | CV MAE (INR, mean ± SD) | Holdout MAE | Holdout RMSE | Holdout R² | Fit (s) | Predict (ms/row) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Gradient Boosting Regressor | 288,219 ± 31,188 | 285,033 | 927,635 | 0.367 | 16.56 | 0.024 |
| 2 | Extra Trees Regressor | 295,949 ± 22,455 | 291,178 | 902,005 | 0.402 | 36.47 | 0.041 |
| 3 | Random Forest Regressor | 301,989 ± 22,200 | 305,726 | 946,707 | 0.341 | 28.95 | 0.044 |
| 4 | Lasso Regression | 380,259 ± 18,246 | 356,177 | 891,219 | 0.416 | 1.92 | 0.008 |
| 5 | Ridge Regression | 382,036 ± 17,991 | 357,704 | 888,490 | 0.420 | 0.10 | 0.008 |
| 6 | Multiple Linear Regression | 386,707 ± 18,716 | 362,467 | 891,137 | 0.416 | 0.10 | 0.008 |
| 7 | Simple Linear Regression (age only) | 478,270 ± 27,270 | 463,552 | 1,080,441 | 0.142 | 0.02 | 0.005 |

## Empirical selection

**Gradient Boosting Regressor** had the lowest mean five-fold grouped-CV MAE and is saved as the selected pipeline. This decision follows the measured validation results, not the model family. Compare its holdout metrics against CV to assess the generalization gap. The comparison is preliminary: the datasets have differing coverage and do not include listing dates, so temporal and source-held-out validation remain important.

## Algorithm principles and trade-offs

| Algorithm | Mathematical principle | Why it can fit this problem | Strengths | Limitations |
|---|---|---|---|---|
| Simple Linear Regression | OLS with one predictor: minimizes squared residuals for price as a linear function of vehicle age. | Transparent depreciation-only benchmark. | Very interpretable and fast. | Omits mileage, model, and vehicle configuration; likely underfits. |
| Multiple Linear Regression | OLS estimates coefficients for all transformed predictors by minimizing squared residuals. | Quantifies additive relationships and provides a linear baseline. | Fast, coefficient-based interpretation. | Sensitive to collinearity, outliers, and nonlinear effects. |
| Ridge Regression | OLS plus L2 coefficient penalty: minimizes squared error + αΣβ². | Stabilizes correlated numeric and one-hot vehicle features. | Controls coefficient variance while retaining features. | Shrinks but does not eliminate irrelevant coefficients; linear response assumption. |
| Lasso Regression | OLS plus L1 penalty: minimizes squared error + αΣ|β|. | Can regularize the high-dimensional one-hot design and produce sparse coefficients. | Embedded feature sparsity and useful model selection aid. | May choose one among correlated predictors arbitrarily; α-sensitive. |
| Random Forest Regressor | Averages bootstrap decision trees with random feature subsets. | Captures nonlinear depreciation, thresholds, and interactions. | Robust nonlinear baseline; less scaling-sensitive. | Larger inference/storage cost; extrapolates poorly beyond observed ranges. |
| Extra Trees Regressor | Averages trees with randomized split thresholds and feature subsets. | Reduces tree variance and models nonlinear interactions. | Often fast and effective on mixed tabular features. | Can have higher bias; importances can favor high-cardinality features. |
| Gradient Boosting Regressor | Adds shallow trees sequentially to fit residual gradients of a robust Huber loss. | Learns additive nonlinear corrections and feature interactions. | Flexible with controlled tree depth and robust loss. | Sequential fit is slower and sensitive to learning-rate/tree-count choices. |

## Interpretation and limitations

- MAE is the primary selection metric because it is directly interpretable in INR; RMSE highlights costly large misses and R² gives a scale-free fit summary.
- `Simple Linear Regression` has only age as an input, so it is illustrative and is not an equal-feature competition against multivariable models.
- Linear and tree pipelines receive algorithm-appropriate numeric treatment: linear models use log1p and scaling; tree models use unscaled numeric features. All nominal categories use one-hot encoding with rare-category grouping and unknown-category handling.
- Reported fit time is one final fit on the training partition; CV time is separate. Prediction latency is measured on the complete holdout batch and divided by row count; it is not single-request cold-start latency.
- The datasets combine differing sources and include source-specific price distributions. Grouping by vehicle name reduces name leakage, but does not replace source-held-out or time-based evaluation.
- Fixed hyperparameters keep this comparison reproducible. A later tuning study should use nested/grouped CV and retain an untouched final test set.

## Files

- `preprocessed_model_comparison.csv`: consolidated metrics and timing.
- `preprocessed_model_cv_scores.csv`: per-fold validation metrics.
- `preprocessed_used_car_price_model.joblib`: selected fitted preprocessing + regression pipeline.
- `preprocessed_model_metadata.json`: schema, split strategy, and selected model.
