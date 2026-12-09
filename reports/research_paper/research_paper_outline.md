# Research Paper Outline and Evidence Register

**Working title:** Predictive Modeling of Used Car Prices Using Multiple Regression and Ensemble Regressors  
**Formatting target:** IEEE conference proceedings, IEEEtran conference mode.  
**Evidence rule:** All empirical claims must be traceable to a checked project artifact or source file. The `reports/model_evaluation` holdout is already reused during project iteration and is therefore a development holdout, not a final untouched test set.

## 1. Title

State the used-car price prediction task, comparative regression approach, and explainability. Avoid implying deployment validity or general-market superiority.

**Evidence:** Project title; scope in `README.md`; modeling script and actual input schema.

## 2. Abstract

Summarize motivation, four-source Indian listing data, preprocessing, grouped validation, model families, best cross-validation result, holdout result with reuse caveat, SHAP/permutation analysis, and the main limitation. No claims should exceed the evidence register in Sections III–VIII.

**Evidence:** `reports/eda/eda_summary.json`; `reports/preprocessing/preprocessing_summary.json`; `reports/optimization/optimization_comparison.csv`; `reports/ensembles/ensemble_comparison.csv`; `reports/model_evaluation/test_metrics.csv`; `reports/explainability/explainability_metadata.json`.

## 3. Index Terms

Used-car valuation; regression; ensemble learning; grouped cross-validation; feature engineering; SHAP; model evaluation.

## I. Introduction

Motivate transparent and consistent used-car valuation; define the project’s supervised regression problem and its research questions: how baseline linear models compare with tree ensembles, whether bounded tuning/ensembling improves grouped validation, and what the selected predictor uses. Frame price predictions as listing-based estimates in INR, not causal premiums or Ghana-market values.

**Evidence:** Project data/schema, intended Streamlit interface, and limitations from `README.md` and evaluation report. Literature context: verified automotive regression articles and general methodological references.

## II. Related Works and Literature Review

Review prior used-car regression comparisons, linear modeling, tree ensembles, boosting, bagging, stacking, and post-hoc explainability. Distinguish literature results from this project’s results; do not compare raw metrics across datasets with different targets, units, sampling, and split protocols.

**Evidence:** Bibliographic records and publisher/venue pages for each cited source. Candidate verified sources include Muti and Yıldız (2023), Fayyaz et al. (2025), Breiman (1996, 2001), Friedman (2001), Wolpert (1992), and Lundberg and Lee (2017).

## III. Materials and Methodology

### A. Data Sources and Cohort Construction

Document raw rows/features per file, INR conversion for the 301-row lakh target, harmonized common fields, exact normalized deduplication, passenger-car filter, model cohort size, and split sizes.

**Evidence:** `reports/eda/eda_summary.json`, `reports/preprocessing/preprocessing_summary.json`, `eda/perform_eda.py`, `used_car_price_model.py`.

### B. Variables and Data Quality

Define target and seven model-time inputs; distinguish pooled EDA-only features (Make, Engine_CC) from deployed/model inputs. Report missingness, duplicates, target skew, suspicious-but-not-automatically-removed tails, source comparability, and possible leakage fields.

**Evidence:** `reports/eda/EDA_report.md`, `source_profile.csv`, `feature_missingness.csv`, `extreme_observations_review.csv`, code-level feature list.

### C. Preprocessing and Feature Engineering

Describe training-fold imputers, one-hot encoding and rare-category handling, owner mapping/count, Vehicle_Age reference year, annual mileage, age-mileage interaction, linear log transforms/scaling, tree raw scales, and non-deletion of legitimate outliers. Explain why `Present_Price` and `Source` were excluded.

**Evidence:** `used_car_preprocessing.py`, `preprocessing_audit.py`, preprocessing report, pipeline construction in model/tuning scripts.

### D. Algorithms and Optimization

Give equations and concise theory for simple/multiple least squares, Ridge, Lasso, Random Forest, Extra Trees, Gradient Boosting, and the explored voting, bagging, stacking, weighted, and linear/nonlinear hybrid models. Report RandomizedSearchCV ranges/configuration, five-fold GroupKFold, objective (INR MAE), runtime, and unavailable methods (Optuna, scikit-optimize, XGBoost) accurately.

**Evidence:** `used_car_price_model.py`, `tune_used_car_models.py`, `ensemble_model.py`, `evaluate_used_car_ensembles.py`, optimization/ensemble metadata and CSV outputs.

### E. Validation and Metrics

Define group-aware 80/20 split and five-fold GroupKFold by normalized vehicle name; define MAE, MSE, RMSE, R² and MAPE. Explain the development-holdout reuse, grouped bootstrap comparison, residual diagnostics, price bands, and limits to claims about generalization.

**Evidence:** `reports/model_evaluation/evaluation_report.md`, `evaluation_metadata.json`, `test_metrics.csv`, `performance_by_price_band.csv`, `holdout_predictions_residuals.csv`; inspect diagnostic implementation before describing tests.

### F. Explainability

Describe fitted Gradient Boosting TreeSHAP global/local analysis, holdout sample size, permutation importance and PDP; distinguish attribution/model reliance from causation and note high-cardinality vehicle-name issues. State absent inputs (standalone make and engine size).

**Evidence:** `explain_used_car_model.py`, explainability report/metadata, SHAP importance, permutation CSVs and generated figures.

## IV. System Design and Implementation

Describe the actual Streamlit flow, prediction service validation, schema-versioned cached model loading, saved model artifacts, model comparison, explanations, existing performance/data views, SVG brand assets, and dated INR-to-GHS reference conversion. Clearly separate app behavior from offline experiment scripts. Describe the active schema-v4 artifact and differentiate model-selection metrics from app behavior.

**Evidence:** `app.py`, `model_registry.py`, `prediction_service.py`, model metadata, saved artifact paths, requirements. Confirm actual artifact selected at runtime.

## V. Experimental Setup and Model Development

Specify source cohorts, feature schema, hardware/runtime caveat (timings are environment-dependent), seeds, split/CV, baseline algorithm configurations, search budgets, and ensemble construction/OOF stacking. Keep baselines, tuned models, and ensemble comparisons in separate tables.

**Evidence:** code parameters and metadata, candidate CSVs, comparison outputs. Search budgets were bounded, not exhaustive; Lasso convergence warnings need a caveat.

## VI. Results and Performance Evaluation

Include tables for source/cohort profile, features, individual baseline/optimized models, ensembles, full evaluation metrics, and SHAP/permutation importance. Include checked plots for source price distribution, actual versus predicted, residuals, and SHAP. Report fold dispersion and paired group-bootstrap interval. Do not designate the reused holdout as a final test.

**Evidence:** canonical outputs listed above plus source figures. Recompute/verify chosen table values against CSVs when drafting.

## VII. Discussion

Discuss the cross-validation MAE winner (tuned Gradient Boosting) against holdout trade-offs (weighted ensemble’s smaller MAE; Extra Trees’ smaller RMSE and largest R²), lack of evidence for statistically reliable ensemble gain, heteroscedasticity and high-price underprediction, SHAP drivers, data/source confounding, and practical implications for buyers, sellers, and marketplaces.

**Evidence:** grouped CV tables, bootstrap interval, price-band table, residual table, SHAP/PDP/permutation tables. Explain results as associations/model behavior only.

## VIII. Limitations and Future Work

Report no dates/listing condition/accident history/region normalization; different source composition and collection process; one repeated development holdout; no temporal/source-held-out external validation; model-name leakage/memorization risks despite grouping; structural absence of specs from core model; uncalibrated uncertainty; bounded search; Lasso convergence warnings; unresolved metadata mismatch if not remediated. Propose a new untouched later/source-held-out sample, nested grouped model selection, richer variables, calibration/conformal intervals, uncertainty and subgroup audits, and model-artifact/version consistency.

**Evidence:** EDA/evaluation reports; application code; artifacts and metadata; scripts and package availability.

## IX. Conclusion

Summarize what the implemented pipeline can support: reproducible comparisons on this cohort and descriptive model explanations. State the selected CV model and measured development-holdout values with caveat. Avoid market-wide or causal claims.

**Evidence:** Tables VI-A to VI-D and documented limitations.

## References

Use only verified records with accurate volume, issue, pages, year, and DOI/URL where available. Apply IEEE numeric citation order and ensure each in-text citation maps to a bibliography entry.

**Evidence:** IEEE author-center formatting guidance plus publisher/proceedings/source pages for cited academic papers. No fabricated conference citation or DOI.

## Verification ledger

| Topic | Verified evidence | Paper treatment |
|---|---|---|
| Cohort | 14,828 raw rows; 12,805 deduplicated common-field EDA rows; 12,720 passenger-car modeling rows after removing 85 two-wheelers | Report each stage distinctly |
| Model schema | 7 raw features: vehicle name, age, mileage, fuel, seller, transmission, owner | Do not claim engine/make as trained inputs |
| Validation | 10,108 training / 2,612 development holdout; five-fold GroupKFold by normalized vehicle name | State holdout is repeatedly reused, not final |
| Model selection | Tuned GB CV MAE ₹279,198 ± ₹32,471; weighted ensemble ₹279,716 ± ₹25,432 | GB is CV MAE candidate; no robust ensemble superiority |
| Development holdout | Weighted ensemble MAE ₹278,247; tuned GB ₹280,762; ET RMSE ₹866,731 and R² 0.448 | Metric-specific trade-off; paired group bootstrap CI includes zero |
| XAI | GB TreeSHAP top encoded inputs: vehicle age, diesel, transmission categories, age-mileage interaction; permutation ranks age, transmission, fuel | Model reliance only, not causal claims |
| System | Streamlit app loads schema-v4 `preprocessed_used_car_price_model.joblib`; current registry also loads tuned/ensemble files if present | Describe prediction architecture using the active versioned artifacts |
| Tuning availability | Randomized search implemented; Optuna, scikit-optimize, XGBoost unavailable | Do not imply they were run |
| PDF build | IEEEtran conference LaTeX is the formatting foundation | Output source and figure assets; report if compiler unavailable |
