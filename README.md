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
python used_car_price_model.py
```

The script compares Ridge Regression, Random Forest, and Extra Trees. Each candidate receives randomized hyperparameter search with five-fold grouped cross-validation on the training partition. Both cross-validation and the 20% holdout keep normalized vehicle names together, reducing leakage from repeated listings for the same named model. It selects by cross-validation MAE, evaluates on the holdout, then refits the winning configuration on all eligible rows for deployment.

Outputs:

- `best_optimized_used_car_price_model.joblib`: fitted preprocessing and regression pipeline.
- `model_metadata.json`: data sources, feature schema, selected model, and training setup.
- `model_comparison.csv`: cross-validation and holdout metrics for each candidate.

## Run the prediction app

```bash
streamlit run app.py
```

Run training before launching the app so the model and metadata files exist. The app uses the same model input fields and reference year as training. Predictions are estimates based on the supplied Indian listings, not guaranteed transaction prices or Ghana-market valuations.

## Limitations

The sources differ in coverage, collection context, and feature availability. Grouped holdout metrics reduce leakage between rows with the same normalized vehicle name, but do not establish performance on a new region, later time period, or unseen source. Treat estimates as experimental until validated against representative, recent transactions from the intended market.
