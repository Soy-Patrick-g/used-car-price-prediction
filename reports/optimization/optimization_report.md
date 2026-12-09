# Hyperparameter Optimization Results

## Method

The search used 12,720 passenger-car records, the existing grouped 80/20 holdout, and the same five fixed GroupKFold splits for all baseline and tuned models. Splits group normalized vehicle names. Every transform remains inside the estimator pipeline and is refit within each fold. RandomizedSearchCV optimized negative MAE; the holdout was evaluated after tuning and did not guide selection. The target and reported errors are INR.

Randomized search sampled bounded spaces (tree counts 100–500, depth, split/leaf sizes, feature fractions, sampling fractions, boosting learning rate, and log-spaced Ridge/Lasso alpha). Two candidates were searched for Random Forest and Extra Trees, four for Gradient Boosting, 24 for Ridge, and 12 for Lasso. Baseline CV and holdout metrics come from the already completed comparison using the same split seed, grouped folds, and model pipelines. The tree-family search is deliberately compute-bounded, so its selected configuration is the best among a small random sample, not an exhaustive global optimum.

Optuna, scikit-optimize, and XGBoost are not installed in the active environment; Bayesian search and XGBoost were therefore not run. The existing GradientBoostingRegressor is Scikit-learn's implementation. A small follow-up grid around the winning randomized configurations is recommended before claiming tuned optima.

## Results

| Model | Baseline CV MAE | Tuned CV MAE | CV MAE reduction (%) | Baseline holdout MAE | Tuned holdout MAE | Holdout RMSE (tuned) | Holdout R² (tuned) | Search (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gradient Boosting Regressor | 288,219 | 279,198 | +3.13% | 285,033 | 280,762 | 904,592 | 0.398 | 39.8 |
| Extra Trees Regressor | 295,949 | 285,791 | +3.43% | 291,178 | 282,068 | 866,731 | 0.448 | 304.0 |
| Random Forest Regressor | 301,989 | 292,299 | +3.21% | 305,726 | 288,384 | 875,401 | 0.437 | 198.7 |
| Ridge Regression | 382,036 | 361,019 | +5.50% | 357,704 | 345,733 | 927,197 | 0.368 | 14.7 |
| Lasso Regression | 380,259 | 368,969 | +2.97% | 356,177 | 347,594 | 901,239 | 0.403 | 133.3 |

Lowest grouped-CV MAE was obtained by **Gradient Boosting Regressor** at 279,198 INR (SD 29,043). The holdout is a one-time generalization check; it is not the selection metric.

### Selected configuration

```json
{
  "regressor__learning_rate": 0.015957084694148364,
  "regressor__max_depth": 3,
  "regressor__max_features": 0.75,
  "regressor__min_samples_leaf": 8,
  "regressor__min_samples_split": 6,
  "regressor__n_estimators": 199,
  "regressor__subsample": 0.6571467271687763
}
```

## Interpretation

Gradient Boosting is selected by grouped-CV MAE; Extra Trees has the strongest tuned holdout R² (0.448) and lowest tuned holdout RMSE (₹866,731), so the MAE winner is not the winner on every loss. All five tuned candidates improved holdout MAE on this single fixed split, but the absolute CV gains are modest (about 3–6%), and this holdout check should not be treated as an independent estimate after repeated project iterations.

Lasso emitted convergence warnings for some sampled candidates. Its best candidate used a comparatively strong alpha (7,114) and was among the fast fits, but Lasso's ranking should be rechecked after target rescaling or a stricter solver-convergence run before interpreting sparse coefficients.

A lower CV MAE is evidence that a parameter setting improves average absolute error across unseen vehicle-name groups. Compare the holdout MAE change as a sanity check: a large CV gain paired with worse holdout error may indicate split sensitivity or overfitting to the validation folds. RMSE and R² add context for large errors and overall fit; they are not the search objective. Search time includes the full candidate-by-fold evaluation and refit.

## Visualizations

![Grouped CV baseline and tuned MAE](fig01_cv_mae_comparison.svg)

![Holdout MAE change](fig02_holdout_mae_change.svg)

## Reproducibility and files

- `optimization_comparison.csv`: baseline/tuned CV and holdout metrics, timing, and parameters.
- `random_search_candidates.csv`: all sampled candidates and CV scores.
- `optimization_metadata.json`: split and search configuration.
- `best_tuned_model.joblib`: best tuned pipeline; existing app model artifact remains untouched.
- `fig01_cv_mae_comparison.svg` and `fig02_holdout_mae_change.svg`: publication-quality vector charts.
