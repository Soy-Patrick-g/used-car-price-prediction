# Exploratory Data Analysis: Used-Car Prices

## Scope and reproducibility

This analysis profiles all four CSV files bundled in `data/raw/`. Prices are expressed in INR; prices in `car_data_301.csv` were multiplied by 100,000 because that source records selling prices in lakh units. Harmonized summaries use the intersection of core fields, require nonmissing vehicle name/year/price/mileage/fuel/seller/transmission/owner, require positive price, nonnegative mileage, and model year from 1980 through 2026, then remove exact duplicates on those normalized core fields. This does not assert that all four sources represent the same sampling frame or time period.

## Dataset profile

Combined raw rows: **14,828**. Valid core rows before deduplication: **14,828**. Harmonized unique rows: **12,805**. Removed repeated core records: **2,023**.

| Source | Rows | Features | Missing cells | Duplicate rows |
|---|---:|---:|---:|---:|
| car_data_301.csv | 301 | 9 | 0 | 2 |
| car_details.csv | 4,340 | 8 | 0 | 763 |
| car_details_v3.csv | 8,128 | 13 | 1,100 | 1,202 |
| car_details_v4.csv | 2,059 | 20 | 745 | 0 |

Feature schemas and original data types are in `source_profile.csv`. The sources share price, year, vehicle name, mileage, fuel, seller, transmission, and owner information after mapping. `Car details v3.csv` and v4 contain technical specifications, but these fields are incomplete and not shared across all sources. Engine capacity is available for approximately 67.5% of the harmonized records; other specification fields are source-specific.

### Feature definitions and category coverage

| Harmonized feature | Description | Coverage/notes |
|---|---|---|
| `Car_Name` | Source vehicle/model text; v4 combines Make and Model | High-cardinality; spelling/trim conventions vary by source |
| `Make` | Manufacturer | Explicit only in v4; manufacturer chart is v4-only |
| `Year` / `Vehicle_Age` | Manufacture year / 2026 − year | Year ranges 1983–2022 in retained records |
| `Price_INR` | Selling price target | Legacy 301-row source converted from lakh to INR |
| `Kms_Driven` | Reported distance on odometer | Three records exceed 1,000,000 km; inspect before modeling |
| `Fuel_Type`, `Seller_Type`, `Transmission`, `Owner` | Source categorical fields | Labels differ between sources; all distinct values are listed in `categorical_levels.csv` |
| `Engine_CC` | Numeric engine displacement parsed from specifications | Available for 8,643 records (67.5%); v3/v4 only |

The 301-row file contains 85 records whose names identify motorcycle/scooter makes or models (including Bajaj, Hero, Royal Enfield, Yamaha, TVS, KTM, and Activa). These are not passenger cars. Decide whether to exclude them for a car-only study or report a separate two-wheeler analysis; their inclusion can alter mileage and price relationships.

## Price distribution and source comparability

Across the harmonized rows, mean selling price is ₹694,205, median ₹434,999, standard deviation ₹1,166,162, and range ₹10,000–₹35,000,000. The price distribution has skewness 9.34; its central 50% spans ₹250,000–₹700,000. The skew and gap between median and mean support reporting median and percentile statistics alongside averages.

![Price distributions by source](fig01_price_distributions.svg)

![Numeric predictor distributions](fig08_numeric_distributions.svg)

Source-specific medians and ranges are in `price_summary_by_source.csv`. The values differ substantially by source, reflecting different datasets and coverage. A pooled category comparison can therefore mix vehicle effects with source, model-year, and collection differences. The harmonized pool is useful for exploratory pattern finding, not a causal estimate of feature effects.

Within-source rank correlations show whether pooled patterns are consistent across datasets:

| Source | Feature | n | Spearman ρ |
|---|---|---:|---:|
| car_data_301.csv | Vehicle_Age | 299 | -0.279 |
| car_data_301.csv | Kms_Driven | 299 | 0.143 |
| car_details.csv | Vehicle_Age | 3,577 | -0.700 |
| car_details.csv | Kms_Driven | 3,577 | -0.306 |
| car_details_v3.csv | Vehicle_Age | 6,875 | -0.705 |
| car_details_v3.csv | Kms_Driven | 6,875 | -0.289 |
| car_details_v3.csv | Engine_CC | 6,669 | 0.481 |
| car_details_v4.csv | Vehicle_Age | 2,054 | -0.522 |
| car_details_v4.csv | Kms_Driven | 2,054 | -0.282 |
| car_details_v4.csv | Engine_CC | 1,974 | 0.737 |

## Relationships with price

Spearman rank correlation is used because prices are skewed and relationships may be monotonic without being linear. Correlations describe association, not an isolated causal effect; year and age are deterministic complements under the fixed reference year.

| Feature | Complete pairs | Spearman ρ | p-value |
|---|---:|---:|---:|
| Vehicle_Age | 12,805 | -0.697 | <1e-300 |
| Kms_Driven | 12,805 | -0.300 | 2.94e-265 |
| Engine_CC | 8,643 | 0.554 | <1e-300 |

![Vehicle age versus price](fig02_age_price.svg)

![Mileage versus price](fig03_mileage_price.svg)

![Spearman correlation heatmap](fig04_spearman_heatmap.svg)

The scatterplots use a logarithmic price axis and clip the display to the 1st–99th percentile range on each axis to make the dense center visible; extreme observations remain in the analysis tables. The full numerical summaries and correlation matrix are in `numeric_summary.csv` and `spearman_correlations.csv`.

## Categorical features and vehicle identity

Fuel, transmission, seller, and owner group summaries are provided in `price_by_*.csv`. Their medians and interquartile ranges describe the observed mix; they should not be interpreted as adjusted premiums because categories co-vary with vehicle class, source, age, and price. Kruskal–Wallis results in `categorical_tests.csv` test unadjusted differences and are not causal evidence.

![Price by fuel type](fig05a_price_by_fuel.svg)

![Price by transmission](fig05b_price_by_transmission.svg)

Manufacturer analysis is limited to v4, which explicitly supplies a Make field. The chart shows the 14 most represented makes among makes with at least 15 records; the CSV contains all makes. Model-name price summaries are also available for the most frequent harmonized names.

![Manufacturer price distributions](fig06_make_price_v4.svg)

## Engine and other technical attributes

Engine capacity is numerically parsed from the v3 and v4 text fields; it is observed for 8,643 harmonized records. This feature cannot be assessed over the full pooled sample without imputation or source-aware modeling. The scatterplot is descriptive and can reflect make/model mix and source differences.

![Engine capacity versus price](fig07_engine_price.svg)

## Data quality, extremes, and leakage

The check found no nonpositive prices, negative mileage, or years outside 1980–2026 among accepted core rows. Raw source duplicate counts and optional-field missingness are in `source_profile.csv`; source-level validity and IQR flags are in `data_quality_flags.csv`. IQR flags identify statistical tail values only. They are not evidence of an error: extreme prices can be genuine high-end vehicles, while very low prices may reflect old vehicles, condition, or source-specific conventions. Inspect listings and vehicle attributes before excluding them.

The source-specific 1.5×IQR rule flags 725 price observations for review. The highest values include a ₹35,000,000 Ferrari 488 GTB and a ₹24,000,000 Lamborghini Huracan in v4; their model identities make them plausible luxury-car extremes, but listing-level verification is still needed. IQR flags are not automatic errors.
Observed mileage ranges include a maximum of 2,360,457 km in v3; three rows exceed one million km and one record reports zero kilometres. These values are review candidates, not automatically invalid records. `extreme_observations_review.csv` lists flagged records for manual inspection. The data contain no accepted negative mileage, nonpositive prices, or manufacture years outside 1980–2026. There are no listing dates, so temporal validation cannot be designed from these files alone.

Potential leakage and comparability concerns:

- The 301-row source has `Present_Price`, a potentially strong valuation field, but it is absent from the larger sources and is excluded from the harmonized model. Its availability at prediction time and definition should be validated before use.
- Repeated core records occur across/in sources; normalized exact repeats were removed. Near-duplicate listings may remain. Grouped evaluation by normalized vehicle name is preferable to a purely random row split.
- Source identity can encode different collection processes and market composition. Do not use `Source` as a predictor for a general market estimate unless the production source is known and source-held-out validation supports it.
- `Car_Name` is high-cardinality and can memorize frequent names. Keep it only with rare-category handling and grouped validation; also compare a model without it.
- A random holdout does not establish performance over time, in a new region, or on an unseen data source. Use temporal or source-held-out evaluation for those claims.

### Measured relationships and raw group differences

Within-source age-price correlations are negative in all four datasets (ρ ranges from −0.279 to −0.705), supporting vehicle age as a strong predictive feature. Mileage-price correlations are negative in the three larger car datasets (ρ≈−0.282 to −0.306), but positive in the 301-row source (ρ=+0.143, n=299). That smaller source includes 85 motorcycles/scooters, so its different vehicle mix is a plausible reason the pooled mileage relationship should be treated cautiously.
Engine capacity is positively associated with price in the two sources that supply it: ρ=0.481 (v3, n=6,669) and ρ=0.737 (v4, n=1,974). Its utility should be evaluated on a specification-rich subset and checked against source/model composition.
Unadjusted pooled medians are ₹550,000 for diesel versus ₹325,000 for petrol, and ₹1,350,000 for automatic versus ₹385,000 for manual. These differences likely include vehicle class and source mix; `price_by_category_by_source.csv` provides within-source summaries.
In the v4 manufacturer data, the median is ₹3,850,000 for Mercedes-Benz, ₹3,550,000 for BMW, and ₹525,000 for Maruti Suzuki. Manufacturer/model effects are therefore potentially strong, but model trims and vehicle age remain confounders.
Kruskal–Wallis tests show unadjusted distribution differences for the tested fuel, transmission, and seller categories (all p<0.001). With this sample size, small differences can also be statistically significant; use effect sizes and source-aware modeling rather than p-values alone.

## Findings and commercial implications

1. **Price is strongly right-skewed.** The median better represents a typical listing than the mean; RMSE can be dominated by costly vehicles. Report MAE and segment errors as well as RMSE, and consider log-target modeling only after validating back-transformed errors.
2. **Vehicle age and mileage show monotonic associations with price (see the computed coefficients above).** These are commercially plausible wear/depreciation signals, but associations can vary by model and vehicle class. Test nonlinear terms or tree models and age-by-model interactions.
3. **Make/model and source composition matter.** Manufacturer medians vary in the v4 subset, but make/model comparisons must include sample counts and quantiles because low counts and trim mix make medians noisy.
4. **Fuel and transmission groups differ in the observed sample.** Treat these as conditional features rather than standalone price premiums; confounding and market composition can explain part of the raw gaps.
5. **Engine capacity can add useful specification information, but coverage is limited.** Keep missingness explicit and evaluate a specification-rich subset separately instead of filling absent engine values with an arbitrary number.

## Preprocessing and feature-engineering recommendations

- Preserve source file and row provenance for audits, but exclude source from general-market predictors unless deployment requires it.
- Standardize units and category labels; map owner levels to a consistent ordinal/categorical vocabulary only after checking meaning. Parse engine capacity into numeric cc and separately preserve missingness.
- Validate year, price, and mileage ranges; flag rather than automatically remove IQR outliers. Review flagged rows against listings where possible.
- Deduplicate exact normalized records before splitting; use grouped splits by vehicle/model identity, and add source-held-out and time-based tests where source/date metadata allows.
- Compare feature sets with and without high-cardinality vehicle name and `Present_Price`. Fit all imputers/encoders on training folds only; handle unseen categories.
- Evaluate log(price) as a modeling alternative, but report performance in INR after inverse transformation and compare error by price segment.
- Report median absolute error, MAE, RMSE, R², fold variability, calibration/error by age/fuel/transmission/price segment, and prediction uncertainty.

## Reproducibility outputs

The CSV tables alongside this report contain the detailed profiling, descriptive statistics, quality flags, grouped price summaries, and rank correlations. The SVG figures are vector outputs suitable for academic editing and scaling. The analysis script is `eda/perform_eda.py`.
