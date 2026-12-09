"""Train and evaluate a reproducible model on the bundled CarDekho sources.

Run from the project directory with: python used_car_price_model.py
The harmonized target is INR. The 301-row source stores prices in lakh units;
the other supplied sources store prices in INR.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from used_car_preprocessing import CORE_CATEGORICAL, CORE_NUMERIC, build_pipeline, is_two_wheeler, wrap_log_target

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_FILE = BASE_DIR / "preprocessed_used_car_price_model.joblib"
METRICS_FILE = BASE_DIR / "preprocessed_model_comparison.csv"
METADATA_FILE = BASE_DIR / "preprocessed_model_metadata.json"
REFERENCE_YEAR = 2026
FEATURES = ["Car_Name", "Kms_Driven", "Fuel_Type", "Seller_Type", "Transmission", "Owner", "Vehicle_Age"]
CATEGORICAL = ["Car_Name", "Fuel_Type", "Seller_Type", "Transmission", "Owner"]


def _read_source(filename: str, kind: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    frame = pd.read_csv(path)
    if kind == "legacy_lakh":
        frame = frame.rename(columns={"Car_Name": "Car_Name", "Selling_Price": "price", "Year": "year", "Kms_Driven": "kms", "Fuel_Type": "fuel", "Seller_Type": "seller", "Transmission": "transmission", "Owner": "owner"})
        frame["price"] = pd.to_numeric(frame["price"], errors="coerce") * 100000
    elif kind == "dekho":
        frame = frame.rename(columns={"name": "Car_Name", "selling_price": "price", "year": "year", "km_driven": "kms", "fuel": "fuel", "seller_type": "seller", "transmission": "transmission", "owner": "owner"})
    elif kind == "v4":
        frame["Car_Name"] = frame["Make"].fillna("").astype(str).str.strip() + " " + frame["Model"].fillna("").astype(str).str.strip()
        frame = frame.rename(columns={"Price": "price", "Year": "year", "Kilometer": "kms", "Fuel Type": "fuel", "Seller Type": "seller", "Transmission": "transmission", "Owner": "owner"})
    result = pd.DataFrame({
        "Car_Name": frame["Car_Name"].astype("string").str.strip(),
        "Year": pd.to_numeric(frame["year"], errors="coerce"),
        "Selling_Price": pd.to_numeric(frame["price"], errors="coerce"),
        "Kms_Driven": pd.to_numeric(frame["kms"], errors="coerce"),
        "Fuel_Type": frame["fuel"].astype("string").str.strip(),
        "Seller_Type": frame["seller"].astype("string").str.strip(),
        "Transmission": frame["transmission"].astype("string").str.strip(),
        "Owner": frame["owner"].astype("string").str.strip(),
        "Source": filename,
    })
    return result


def load_data() -> tuple[pd.DataFrame, dict]:
    sources = [
        ("car_data_301.csv", "legacy_lakh"),
        ("car_details.csv", "dekho"),
        ("car_details_v3.csv", "dekho"),
        ("car_details_v4.csv", "v4"),
    ]
    parts = [_read_source(name, kind) for name, kind in sources]
    raw_counts = {part["Source"].iloc[0]: len(part) for part in parts}
    data = pd.concat(parts, ignore_index=True)
    required = ["Car_Name", "Year", "Selling_Price", "Kms_Driven", "Fuel_Type", "Seller_Type", "Transmission", "Owner"]
    data = data.dropna(subset=required).copy()
    data = data[(data["Selling_Price"] > 0) & (data["Kms_Driven"] >= 0) & (data["Year"].between(1980, REFERENCE_YEAR))]
    data = data.drop_duplicates(subset=required).reset_index(drop=True)
    two_wheeler = data["Source"].eq("car_data_301.csv") & data["Car_Name"].map(is_two_wheeler)
    excluded_two_wheelers = int(two_wheeler.sum())
    data = data.loc[~two_wheeler].copy().reset_index(drop=True)
    data["Vehicle_Age"] = REFERENCE_YEAR - data["Year"]
    for col in CATEGORICAL:
        data[col] = data[col].fillna("Unknown").astype(str)
    summary = {"source_rows": raw_counts, "combined_valid_unique_rows": int(len(data)),
               "excluded_two_wheeler_rows": excluded_two_wheelers,
               "currency": "INR", "reference_year": REFERENCE_YEAR}
    return data, summary


def main() -> None:
    data, data_summary = load_data()
    X, y = data[FEATURES], data["Selling_Price"]
    groups = data["Car_Name"].str.casefold()
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_indices, test_indices = next(split.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    train_groups = groups.iloc[train_indices]

    rows = []

    # A regularized linear baseline and two tree ensembles form the comparison.
    candidates = {
        "Ridge Regression": (build_pipeline(Ridge(), model_family="linear"), {"regressor__alpha": [0.1, 1.0, 10.0, 100.0]}),
        "Ridge Regression (log target)": (wrap_log_target(build_pipeline(Ridge(), model_family="linear")), {"regressor__regressor__alpha": [0.1, 1.0, 10.0, 100.0]}),
        "Random Forest": (build_pipeline(RandomForestRegressor(random_state=42, n_jobs=1), model_family="tree"), {
            "regressor__n_estimators": [150, 250], "regressor__max_features": [0.7, 1.0],
            "regressor__min_samples_leaf": [2, 4], "regressor__max_depth": [None, 24]}),
        "Extra Trees": (build_pipeline(ExtraTreesRegressor(random_state=42, n_jobs=1), model_family="tree"), {
            "regressor__n_estimators": [150, 250], "regressor__max_features": [0.7, 1.0],
            "regressor__min_samples_leaf": [2, 4], "regressor__max_depth": [None, 24]}),
    }
    fitted = {}
    for name, (pipeline, params) in candidates.items():
        search = RandomizedSearchCV(pipeline, params, n_iter=min(6, int(np.prod([len(v) for v in params.values()]))),
                                    scoring="neg_mean_absolute_error", cv=GroupKFold(n_splits=5), random_state=42,
                                    n_jobs=2, pre_dispatch=2, refit=True, return_train_score=False)
        search.fit(X_train, y_train, groups=train_groups)
        prediction = search.best_estimator_.predict(X_test)
        rows.append({"Model": name, "CV_MAE": -float(search.best_score_),
                     "Test_MAE": float(mean_absolute_error(y_test, prediction)),
                     "Test_MSE": float(mean_squared_error(y_test, prediction)),
                     "Test_RMSE": float(mean_squared_error(y_test, prediction) ** 0.5),
                     "Test_R2": float(r2_score(y_test, prediction)),
                     "Best_Params": json.dumps(search.best_params_, sort_keys=True)})
        fitted[name] = search.best_estimator_

    results = pd.DataFrame(rows).sort_values("CV_MAE").reset_index(drop=True)
    results.to_csv(METRICS_FILE, index=False)
    best_name = str(results.iloc[0]["Model"])
    best_pipeline = fitted[best_name]
    # Refit the selected configuration on all rows only after holdout evaluation.
    best_pipeline.fit(X, y)
    joblib.dump(best_pipeline, MODEL_FILE)
    metadata = {**data_summary, "artifact_schema_version": 3, "selected_model": best_name, "features": FEATURES,
                "categorical_features": CORE_CATEGORICAL, "numeric_features": CORE_NUMERIC,
                "feature_engineering": ["owner count ordinal normalization", "mileage per year", "log-age × log-mileage interaction"],
                "preprocessing": {"numeric_imputation": "median with missingness indicators", "categorical_imputation": "most_frequent", "nominal_encoding": "one-hot with min_frequency=10", "linear_numeric_transform": "log1p for mileage and mileage/year; standard scaling", "tree_numeric_transform": "raw numeric values; no scaling"},
                "selection_metric": "5-fold grouped CV MAE by normalized vehicle name on training partition",
                "holdout_strategy": "20% group holdout by normalized vehicle name",
                "test_rows": int(len(y_test)), "model_file": MODEL_FILE.name,
                "data_sources": list(data_summary["source_rows"])}
    METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Dataset summary:", json.dumps(data_summary, indent=2))
    print(results[["Model", "CV_MAE", "Test_MAE", "Test_RMSE", "Test_R2"]].to_string(index=False))
    print(f"Selected by cross-validation MAE: {best_name}; saved {MODEL_FILE.name}")


if __name__ == "__main__":
    main()
