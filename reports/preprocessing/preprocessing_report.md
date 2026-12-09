# Preprocessing and Feature Engineering Pipeline

## Reproducible execution

1. `python eda/perform_eda.py`
2. `python preprocessing_audit.py`
3. `python used_car_price_model.py` to run model selection with the integrated core pipeline.

The original CSVs under `data/raw/` are read only. EDA's harmonized output is retained separately. The passenger-car modeling frame contains **12,720 rows** after the explicit two-wheeler scope filter; **85** motorcycles/scooters from the 301-row file are excluded only from the modeling derivative. The grouped audit split contains 10,108 training and 2,612 holdout rows. No learned preprocessing is fitted on the holdout.

## Before and after

The input frame uses seven prediction-time fields: vehicle name, mileage, fuel, seller, transmission, owner, and age. Feature engineering adds owner count, annual mileage, and a log-age × log-mileage interaction. The training-fold fitted linear preprocessor then imputes, transforms and scales numeric columns and one-hot encodes nominal columns, producing 212 encoded training features. See `preprocessing_before_after.csv`, `engineered_numeric_summary.csv`, and `numeric_transform_comparison.csv` for row/column counts, numeric summaries, and raw versus log1p skew.

## Decisions and rationale

### Missing values and imputation

Core input variables were complete in the accepted data. Imputation is still included inside each training pipeline for production robustness. Numeric fields use median imputation plus missing indicators; categorical fields use most-frequent imputation. Engine displacement is available only in v3/v4 and is absent for about one-third of the pooled frame because the other sources do not contain that field. The v4 manufacturer/specification diagnostic retains its 80 missing engine values and imputes within its training partition with a missingness indicator. Within v3/v4, missing specifications are low (about 3%), and the imputation comparison table reports training-partition mean, median, mode, and skew. Median is selected for continuous engine capacity because the measured distribution is right-skewed and high-capacity vehicles make the mean less robust. KNN/iterative imputation is not justified by the small within-source missing fraction and source-dependent missingness; it could create synthetic specifications without better evidence.

Categorical core fields are complete in this snapshot, so mode imputation is a pipeline fallback, not a claim that missing categories were observed. The normalized owner count is ordinal (0, 1, 2, 3+ previous owners); special values such as test-drive and unregistered cars remain categorical and are not coerced into an ordinal count.


### Numeric imputation sensitivity (v4 grouped holdout)

Mean, median, and most-frequent numeric imputations were compared on the same grouped split. All preprocessing was fitted on the training partition; the holdout scores are diagnostic sensitivity results, not a final model benchmark.

| Imputation | MAE (INR) | RMSE (INR) | R² |
|---|---:|---:|---:|
| mean | 869,422 | 1,448,528 | 0.611 |
| median | 869,377 | 1,448,513 | 0.611 |
| most_frequent | 868,888 | 1,448,269 | 0.611 |

The three INR MAEs differ by less than ₹600 on this split (against roughly ₹869k MAE), so the small numeric difference is not meaningful evidence to prefer mode. Median remains the robust default for a right-skewed continuous engine measure.

### Encoding

Fuel, seller, transmission, vehicle name, owner label, manufacturer, and engine class are nominal in the model. They use one-hot encoding with `handle_unknown='ignore'` and minimum category frequency 10, fitted separately in each training fold. This limits rare model-name expansion and handles unseen labels. Owner count is kept as a separate ordered numeric feature because its levels have an actual order. It is never integer-coded as an unordered make/fuel/transmission field.

### Numeric transformations, scaling and target skew

The EDA measured mileage skewness of 11.49, engine-capacity skewness of 1.53, and target-price skewness of 9.34. Linear models apply `log1p` to mileage and mileage/year, then standardize numeric features. Other numeric features are standardized. Tree models keep raw numeric values and do not scale them. The core training script compares raw-target and log1p-target Ridge candidates under grouped cross-validation. On the diagnostic holdout, log1p reduced MAE from about ₹357,704 to ₹281,650 while RMSE was nearly unchanged and slightly higher (about ₹888,490 to ₹891,560). This favors log-target for absolute error on this one split, but final selection follows grouped cross-validation. Predictions are inverse-transformed and scored in INR.


### Target transformation sensitivity

Raw and log1p target models were compared on the same grouped holdout, with predictions inverse-transformed and scored in INR. This is a diagnostic sensitivity result, not the final tuned model benchmark.

| Target transform | MAE (INR) | RMSE (INR) | R² |
|---|---:|---:|---:|
| none (INR) | 357,704 | 888,490 | 0.420 |
| log1p + inverse expm1 | 281,650 | 891,560 | 0.416 |

### Engine and manufacturer features

`Vehicle_Age` is retained from the training reference year. Annual mileage is kilometres divided by max(age, 1), avoiding division by zero. The interaction is `log1p(age) × log1p(km)`, which allows age-related depreciation to vary with use while dampening the extreme mileage tail. Engine categories use explicit bins: ≤1,200 cc, 1,201–1,600 cc, 1,601–2,500 cc, and >2,500 cc; missing engine values are marked `Unknown`. These categories and numeric cc are available in the spec-rich option, not the core all-source model. Manufacturer is explicit only in v4, so the manufacturer-plus-specification diagnostic is v4-only rather than allowing missing Make in v3 to act as a source proxy.

### Outliers and feature selection

No price or mileage IQR fence is used to automatically delete or clip records. EDA flags are retained for manual review; the Ferrari/Lamborghini high-price examples are plausible luxury listings, whereas million-kilometre odometers deserve verification. `Car_Name` remains in the core pipeline because model identity is commercially predictive, but min-frequency grouping and grouped validation reduce direct memorization risk.

The audit produces Spearman correlation, mutual information, encoded variance, RFE, and Extra Trees importance reports using the training partition only. They are diagnostic rankings, not an automatic feature deletion rule. Correlated engineered features (age, annual mileage, interaction) are expected; compare ablation models with grouped cross-validation before dropping them. Categorical MI uses factorized labels explicitly marked discrete, avoiding false ordinal distances.

## Leakage controls

The train/holdout split is grouped by normalized vehicle name. The feature transformer and `ColumnTransformer` are inside the sklearn `Pipeline`; every imputer, encoder, rare-category rule, and scaler is fitted only inside each CV training fold. The `Source` column is retained for auditing and grouping analysis but excluded from predictors. Exact repeated core observations were deduplicated upstream. No listing dates exist, so temporal validation cannot be performed with the supplied data.

## Generated diagnostics

- `preprocessing_before_after.csv`: raw, engineered and encoded sizes.
- `imputation_strategy_comparison.csv`, `imputation_holdout_comparison.csv`: imputation statistics and grouped holdout sensitivity.
- `engineered_numeric_summary.csv`, `numeric_transform_comparison.csv`: engineered numeric profiles and raw/log1p skew comparisons.
- `target_transform_holdout_comparison.csv`: raw versus log1p target models evaluated in INR.
- `feature_correlation_screen.csv`, `feature_mutual_information.csv`.
- `encoded_feature_variance.csv`, `variance_screen_summary.json`.
- `rfe_feature_ranking.csv`, `model_feature_importance.csv`.
- `preprocessing_summary.json`: pipeline and split settings.
