# Used Car Price Prediction

The project trains regression models on four supplied Indian used-car datasets and provides predictions through Streamlit. Prices are harmonized to Indian rupees (INR). The original 301-row `car data.csv` stores its prices in lakh units, so the training workflow multiplies its selling prices by 100,000. The remaining supplied datasets report prices in rupees.

## Data files

Place the source CSVs in `data/raw/` using these names:

- `car_data_301.csv`
- `car_details.csv`
- `car_details_v3.csv`
- `car_details_v4.csv`

The provided versions are included in this repository. The training script harmonizes common fields, removes rows missing core modeling fields, filters implausible years and non-positive prices, then removes exact duplicates across the normalized modeling columns. Source-specific specification fields are not currently used because they are not consistently present in all files.

## Train and evaluate

```bash
pip install -r requirements.txt
python eda/perform_eda.py
python preprocessing_audit.py
python used_car_price_model.py
```

The EDA and preprocessing scripts create detailed analysis tables and figures without changing the source CSVs. The model script compares Simple Linear Regression, Multiple Linear Regression, Ridge, Lasso, Random Forest, Extra Trees, and Gradient Boosting through the leakage-safe preprocessing pipeline in `used_car_preprocessing.py`. The simple regression is an age-only illustrative baseline. The core model filters the 85 identified motorcycles/scooters from the 301-row source because the project scope is used cars; the raw file remains unchanged. All candidates use the same 20% holdout and five-fold grouped cross-validation by normalized vehicle name. Configurations are fixed and documented for a bounded algorithm comparison; the winner is selected by mean cross-validation MAE, then evaluated on holdout and refit on all eligible rows.

The core model uses one-hot encoding for nominal fields, ordinal owner-count engineering, mileage per year, and an age/mileage interaction. Linear models use `log1p` and standard scaling for skewed numeric predictors; tree models use raw scales. An optional engine/manufacturer preprocessing variant is available for specification-rich modeling, while the main model avoids engine fields that are structurally absent from several sources.

Outputs:

- `preprocessed_used_car_price_model.joblib`: fitted preprocessing and regression pipeline; the earlier model artifact is preserved.
- `preprocessed_model_metadata.json`: data sources, feature schema, selected model, and training setup.
- `preprocessed_model_comparison.csv`: consolidated validation, holdout, and timing metrics; the earlier comparison file is preserved.
- `preprocessed_model_cv_scores.csv`: per-fold results for each model.
- `reports/model_comparison_report.md`: principles, strengths, weaknesses, and empirical results.

## Run the prediction app

```bash
streamlit run app.py
```

Run training before launching the app so the model and metadata files exist. The app uses the same model input fields and reference year as training. Predictions are estimates based on the supplied Indian listings, not guaranteed transaction prices or Ghana-market valuations.

## Limitations

The sources differ in coverage, collection context, and feature availability. Grouped holdout metrics reduce leakage between rows with the same normalized vehicle name, but do not establish performance on a new region, later time period, or unseen source. Treat estimates as experimental until validated against representative, recent transactions from the intended market.

## Application features

The Streamlit app loads fitted artifacts once per process through `model_registry.py`; prediction requests do not train models. `prediction_service.py` validates specifications, predicts with the selected, tuned Gradient Boosting, and weighted ensemble artifacts, and creates per-prediction TreeSHAP contributions. Input fields match the model schema: vehicle name, manufacturing year (converted to age), mileage, fuel type, seller type, transmission, and owner count. Engine capacity is not used by the selected model.

The Results view compares model estimates and labels the prediction spread as model disagreement rather than a calibrated interval. Ghana cedi conversion uses a predefined INR-to-GHS reference rate of 0.1289, checked against Wise on 9 December 2026. The source and rate date are shown beside the converted estimate; it is a mid-market reference, not a transaction quote. The Market & models view presents saved grouped-CV/holdout metrics and existing SHAP/PDP artifacts. Holdout metrics are development results because this set was previously used during model selection.

## Interface direction

The Streamlit interface uses a charcoal and racing-orange visual system with a compact automotive valuation flow, SVG identity/empty-state artwork, model comparison, and explainability. Ghana cedi values use the dated INR→GHS reference shown in the app; they are informational conversions, not live market quotes.

## Academic Jupyter Notebook

The complete, presentation-ready workflow is in [`Used_Car_Price_Prediction.ipynb`](notebooks/Used_Car_Price_Prediction.ipynb). It documents the completed EDA, preprocessing, model comparison, optimization, ensembles, evaluation, explainability, and saved-model prediction demonstration. The notebook reads reports and fitted model artifacts using paths relative to the repository; it does not retrain models.

### Open and run

From the project root, create/activate your Python environment, then install the documented dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab notebooks/Used_Car_Price_Prediction.ipynb
```

Alternatively run `jupyter notebook notebooks/Used_Car_Price_Prediction.ipynb`. Select the installed Python 3 kernel, then use **Run All**. Run Jupyter from the project root; the notebook is stored in `notebooks/`, and its code discovers the repository root while figures link to `reports/`. The source data lives under `data/raw/`; the notebook consumes the harmonized EDA file and saved experiment artifacts under `reports/`.

The notebook uses existing project reports and `reports/optimization/best_tuned_model.joblib`. If those generated artifacts are missing in a fresh checkout, reproduce the upstream workflow using the commands in the training section above before opening the notebook. Do not use the existing holdout metrics as an untouched final test estimate; the holdout was consulted during project iterations.


