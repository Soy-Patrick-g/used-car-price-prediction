# Explainability Analysis

The primary explanation target is the tuned Gradient Boosting pipeline (selected by grouped-CV MAE). Tuned Extra Trees is included as a second model family for global permutation comparison. Explanations use raw model inputs, so preprocessing remains inside the fitted pipelines.

## Available model inputs

`Car_Name`, `Kms_Driven`, `Fuel_Type`, `Seller_Type`, `Transmission`, `Owner`, and `Vehicle_Age`. Engine capacity and a separate manufacturer field are absent from this model input schema. `Car_Name` mixes manufacturer/model text, so importance cannot distinguish make from model.

## Global permutation importance

A feature is shuffled across rows and the increase in holdout MAE is measured. Larger positive increases mean the fitted model relied more on that raw input for this sample; correlated fields can share or mask importance. This is predictive reliance, not causal effect. Importance results are in the per-model CSV files and SVG charts.

## SHAP analysis

TreeExplainer was applied to the fitted GradientBoostingRegressor after the exact fitted feature-engineering and preprocessing steps. Global mean absolute SHAP values and summary plots use 800 reproducibly sampled holdout rows. The local waterfall explains the selected prediction relative to the TreeSHAP expected value. Encoded categories are transformed features; aggregate them to raw fields carefully. These are model attributions, not causal effects.

## Partial dependence

PDP curves average model predictions while setting a feature across its observed values. They show model response averaged over the evaluation sample, not an isolated causal effect; correlation among mileage, age, and vehicle name may create implausible feature combinations.

## Individual case

Selected holdout case index 2: predicted price ₹507,253; observed price ₹725,000. The marginal replacement table changes one raw input at a time to background values and reports prediction deltas. These deltas are conditional perturbation summaries and do not add to the prediction like SHAP values.

## Practical interpretation

Buyers can use explanations to understand which recorded characteristics drive the estimate and identify inputs that deserve verification. Sellers can check whether mileage, age, or vehicle identity were entered correctly. Marketplaces can monitor whether predictions depend excessively on vehicle-name categories and flag estimates outside well-supported feature ranges. Do not present these contributions as causal effects or appraisal guarantees.

## SHAP outputs

- `shap_global_importance.csv`: mean absolute and signed SHAP ranking.
- `shap_summary_beeswarm.png/.svg` and `shap_summary_bar.png/.svg`: global summary visualizations.
- `shap_individual_waterfall.png/.svg` and `shap_individual_contributions.csv`: local explanation.

## Files

- `*_permutation_importance.csv/.svg`: global model-specific rankings.
- `pdp_*.csv/.svg`: feature relationship outputs.
- `individual_prediction_explanation.csv/.svg`: one case explanation.
- `explainability_metadata.json`: schema, case, and limitations.
