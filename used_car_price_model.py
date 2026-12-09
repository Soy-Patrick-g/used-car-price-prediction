"""Fair, grouped comparison of seven used-car regression algorithms.

Run: python used_car_price_model.py
All reported prices are INR. Source CSVs are read-only; the mixed 301-row source's
motorcycles/scooters are excluded from the passenger-car modeling derivative.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

from used_car_preprocessing import (
    CORE_CATEGORICAL, CORE_NUMERIC, UsedCarFeatureEngineer,
    build_pipeline, is_two_wheeler,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_FILE = BASE_DIR / "preprocessed_used_car_price_model.joblib"
METRICS_FILE = BASE_DIR / "preprocessed_model_comparison.csv"
CV_FILE = BASE_DIR / "preprocessed_model_cv_scores.csv"
METADATA_FILE = BASE_DIR / "preprocessed_model_metadata.json"
REPORT_FILE = BASE_DIR / "reports" / "model_comparison_report.md"
REFERENCE_YEAR = 2026
FEATURES = ["Car_Name", "Kms_Driven", "Fuel_Type", "Seller_Type", "Transmission", "Owner", "Vehicle_Age"]
CATEGORICAL = ["Car_Name", "Fuel_Type", "Seller_Type", "Transmission", "Owner"]


def load_data() -> tuple[pd.DataFrame, dict]:
    harmonized_path = BASE_DIR / "reports" / "eda" / "harmonized_core_data.csv"
    if not harmonized_path.exists():
        raise FileNotFoundError("Run `python eda/perform_eda.py` to create the harmonized preprocessed dataset first.")
    data = pd.read_csv(harmonized_path).rename(columns={"Price_INR": "Selling_Price"})
    source_counts = {path.name: len(pd.read_csv(path)) for path in sorted(DATA_DIR.glob("*.csv"))}
    two_wheeler_mask = data.Source.eq("car_data_301.csv") & data.Car_Name.map(is_two_wheeler)
    excluded_two_wheelers = int(two_wheeler_mask.sum())
    data = data.loc[~two_wheeler_mask].copy().reset_index(drop=True)
    data["Vehicle_Age"] = REFERENCE_YEAR - data.Year
    for column in CATEGORICAL:
        data[column] = data[column].fillna("Unknown").astype(str)
    return data, {"source_rows": source_counts, "model_rows": int(len(data)),
                  "excluded_two_wheeler_rows": excluded_two_wheelers,
                  "currency": "INR", "reference_year": REFERENCE_YEAR}


def simple_age_pipeline():
    """One-predictor linear baseline, deliberately restricted to vehicle age."""
    return Pipeline([
        ("feature_engineering", UsedCarFeatureEngineer(reference_year=REFERENCE_YEAR, include_specs=False)),
        ("age_only", ColumnTransformer([("age", StandardScaler(), ["Vehicle_Age"])], remainder="drop")),
        ("regressor", LinearRegression()),
    ])


def candidate_models():
    return {
        "Simple Linear Regression (age only)": simple_age_pipeline(),
        "Multiple Linear Regression": build_pipeline(LinearRegression(), model_family="linear"),
        "Ridge Regression": build_pipeline(Ridge(alpha=10.0), model_family="linear"),
        "Lasso Regression": build_pipeline(Lasso(alpha=100.0, max_iter=20000, tol=1e-4), model_family="linear"),
        "Random Forest Regressor": build_pipeline(RandomForestRegressor(
            n_estimators=200, max_features=0.7, min_samples_leaf=2, random_state=42, n_jobs=1), model_family="tree"),
        "Extra Trees Regressor": build_pipeline(ExtraTreesRegressor(
            n_estimators=200, max_features=0.7, min_samples_leaf=2, random_state=42, n_jobs=1), model_family="tree"),
        "Gradient Boosting Regressor": build_pipeline(GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=2, min_samples_leaf=2,
            loss="huber", random_state=42), model_family="tree", force_dense=True),
    }


def metric_values(y_true, prediction):
    return {
        "MAE_INR": float(mean_absolute_error(y_true, prediction)),
        "MSE_INR2": float(mean_squared_error(y_true, prediction)),
        "RMSE_INR": float(mean_squared_error(y_true, prediction) ** 0.5),
        "R2": float(r2_score(y_true, prediction)),
        "MAPE_pct": float(np.mean(np.abs((np.asarray(y_true)-prediction) / np.asarray(y_true))) * 100),
    }


def main():
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    data, data_info = load_data()
    X, y = data[FEATURES], data.Selling_Price.astype(float)
    groups = data.Car_Name.fillna("Unknown").astype(str).str.casefold()
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    cv = GroupKFold(n_splits=5)
    cv_splits = list(cv.split(X_train, y_train, groups_train))

    all_results, fold_rows, fitted_models = [], [], {}
    for name, prototype in candidate_models().items():
        print(f"Evaluating {name}...", flush=True)
        cv_start = time.perf_counter()
        fold_mae, fold_rmse, fold_r2 = [], [], []
        for fold_no, (fit_idx, val_idx) in enumerate(cv_splits, start=1):
            estimator = clone(prototype)
            fold_start = time.perf_counter()
            estimator.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            prediction = estimator.predict(X_train.iloc[val_idx])
            scores = metric_values(y_train.iloc[val_idx], prediction)
            fold_mae.append(scores["MAE_INR"]); fold_rmse.append(scores["RMSE_INR"]); fold_r2.append(scores["R2"])
            fold_rows.append({"Model": name, "Fold": fold_no, "Validation_Rows": len(val_idx), **scores,
                              "Fold_Fit_Predict_Seconds": time.perf_counter()-fold_start})
        cv_seconds = time.perf_counter()-cv_start

        final_model = clone(prototype)
        fit_start = time.perf_counter()
        final_model.fit(X_train, y_train)
        training_seconds = time.perf_counter()-fit_start
        # Median of three full-holdout batch predictions; also report latency per row.
        predict_times=[]
        for _ in range(3):
            start=time.perf_counter(); prediction=final_model.predict(X_test); predict_times.append(time.perf_counter()-start)
        prediction_seconds=float(np.median(predict_times))
        scores=metric_values(y_test,prediction)
        result={"Model":name,"CV_MAE_Mean_INR":float(np.mean(fold_mae)),"CV_MAE_SD_INR":float(np.std(fold_mae,ddof=1)),
                "CV_RMSE_Mean_INR":float(np.mean(fold_rmse)),"CV_R2_Mean":float(np.mean(fold_r2)),
                "Test_MAE_INR":scores["MAE_INR"],"Test_MSE_INR2":scores["MSE_INR2"],
                "Test_RMSE_INR":scores["RMSE_INR"],"Test_R2":scores["R2"],"Test_MAPE_pct":scores["MAPE_pct"],
                "CV_Seconds":cv_seconds,"Final_Training_Seconds":training_seconds,
                "Holdout_Predict_Seconds":prediction_seconds,"Prediction_ms_per_row":prediction_seconds/len(X_test)*1000}
        all_results.append(result); fitted_models[name]=final_model
        print(f"  CV MAE={result['CV_MAE_Mean_INR']:,.0f}; holdout MAE={scores['MAE_INR']:,.0f}; fit={training_seconds:.2f}s",flush=True)

    comparison=pd.DataFrame(all_results).sort_values("CV_MAE_Mean_INR").reset_index(drop=True)
    comparison.insert(0,"CV_Rank",np.arange(1,len(comparison)+1))
    comparison.to_csv(METRICS_FILE,index=False)
    pd.DataFrame(fold_rows).to_csv(CV_FILE,index=False)
    best_name=str(comparison.iloc[0].Model)
    best_model=fitted_models[best_name]
    joblib.dump(best_model,MODEL_FILE)
    best_row=comparison.iloc[0].to_dict()
    metadata={**data_info,"artifact_schema_version":4,"selected_model":best_name,
              "selection_metric":"lowest mean 5-fold grouped CV MAE on training partition",
              "holdout_strategy":"20% GroupShuffleSplit by normalized Car_Name, random_state=42",
              "cv_strategy":"5-fold GroupKFold by normalized Car_Name",
              "features":FEATURES,"categorical_features":CORE_CATEGORICAL,"engineered_numeric_features":CORE_NUMERIC,
              "model_comparison_file":METRICS_FILE.name,"cv_scores_file":CV_FILE.name,
              "test_metrics":best_row,"model_file":MODEL_FILE.name}
    METADATA_FILE.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    write_report(data_info,comparison,len(X_train),len(X_test),best_name)
    print("\nConsolidated model comparison (sorted by grouped CV MAE):")
    print(comparison[["CV_Rank","Model","CV_MAE_Mean_INR","Test_MAE_INR","Test_RMSE_INR","Test_R2","Final_Training_Seconds","Prediction_ms_per_row"]].to_string(index=False))
    print(f"\nSelected by CV MAE: {best_name}. Saved {MODEL_FILE.name}.")


def write_report(data_info, comparison, train_n, test_n, best_name):
    rows=["# Regression Model Comparison", "", "## Experimental design", "",
          f"The comparison uses {data_info['model_rows']:,} passenger-car records, after excluding {data_info['excluded_two_wheeler_rows']} motorcycle/scooter rows from the mixed 301-row source. Prices are in INR; the legacy source's lakh-scale target was converted to INR. All seven estimators use the same 80/20 grouped holdout ({train_n:,} train; {test_n:,} test) and five-fold GroupKFold on training data, grouped by normalized vehicle name. Preprocessing is fit inside each model pipeline in every fold. The test split was not used to choose hyperparameters or rank the winner.",
          "", "Simple Linear Regression uses vehicle age alone as an illustrative univariate baseline. The remaining models use the same engineered inputs and one-hot treatment for nominal variables. Target remains INR for all models. Hyperparameters are fixed in the source to keep this algorithm comparison bounded and reproducible; cross-validation estimates performance rather than tuning each model's parameter space.",
          "", "## Comparison results", "",
          "The table is ordered by mean grouped-CV MAE. Holdout metrics are reported for a final check. Timing separates five-fold CV, final training fit, and median of three batch predictions over the same holdout.",
          "", "| Rank | Model | CV MAE (INR, mean ± SD) | Holdout MAE | Holdout RMSE | Holdout R² | Fit (s) | Predict (ms/row) |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for _,r in comparison.iterrows():
        rows.append(f"| {int(r.CV_Rank)} | {r.Model} | {r.CV_MAE_Mean_INR:,.0f} ± {r.CV_MAE_SD_INR:,.0f} | {r.Test_MAE_INR:,.0f} | {r.Test_RMSE_INR:,.0f} | {r.Test_R2:.3f} | {r.Final_Training_Seconds:.2f} | {r.Prediction_ms_per_row:.3f} |")
    rows += ["", f"## Empirical selection", "", f"**{best_name}** had the lowest mean five-fold grouped-CV MAE and is saved as the selected pipeline. This decision follows the measured validation results, not the model family. Compare its holdout metrics against CV to assess the generalization gap. The comparison is preliminary: the datasets have differing coverage and do not include listing dates, so temporal and source-held-out validation remain important.", "", "## Algorithm principles and trade-offs", "", "| Algorithm | Mathematical principle | Why it can fit this problem | Strengths | Limitations |", "|---|---|---|---|---|"]
    explanations=[
        ("Simple Linear Regression", "OLS with one predictor: minimizes squared residuals for price as a linear function of vehicle age.", "Transparent depreciation-only benchmark.", "Very interpretable and fast.", "Omits mileage, model, and vehicle configuration; likely underfits."),
        ("Multiple Linear Regression", "OLS estimates coefficients for all transformed predictors by minimizing squared residuals.", "Quantifies additive relationships and provides a linear baseline.", "Fast, coefficient-based interpretation.", "Sensitive to collinearity, outliers, and nonlinear effects."),
        ("Ridge Regression", "OLS plus L2 coefficient penalty: minimizes squared error + αΣβ².", "Stabilizes correlated numeric and one-hot vehicle features.", "Controls coefficient variance while retaining features.", "Shrinks but does not eliminate irrelevant coefficients; linear response assumption."),
        ("Lasso Regression", "OLS plus L1 penalty: minimizes squared error + αΣ|β|.", "Can regularize the high-dimensional one-hot design and produce sparse coefficients.", "Embedded feature sparsity and useful model selection aid.", "May choose one among correlated predictors arbitrarily; α-sensitive."),
        ("Random Forest Regressor", "Averages bootstrap decision trees with random feature subsets.", "Captures nonlinear depreciation, thresholds, and interactions.", "Robust nonlinear baseline; less scaling-sensitive.", "Larger inference/storage cost; extrapolates poorly beyond observed ranges."),
        ("Extra Trees Regressor", "Averages trees with randomized split thresholds and feature subsets.", "Reduces tree variance and models nonlinear interactions.", "Often fast and effective on mixed tabular features.", "Can have higher bias; importances can favor high-cardinality features."),
        ("Gradient Boosting Regressor", "Adds shallow trees sequentially to fit residual gradients of a robust Huber loss.", "Learns additive nonlinear corrections and feature interactions.", "Flexible with controlled tree depth and robust loss.", "Sequential fit is slower and sensitive to learning-rate/tree-count choices."),
    ]
    for item in explanations: rows.append("| " + " | ".join(item) + " |")
    rows += ["", "## Interpretation and limitations", "", "- MAE is the primary selection metric because it is directly interpretable in INR; RMSE highlights costly large misses and R² gives a scale-free fit summary.", "- `Simple Linear Regression` has only age as an input, so it is illustrative and is not an equal-feature competition against multivariable models.", "- Linear and tree pipelines receive algorithm-appropriate numeric treatment: linear models use log1p and scaling; tree models use unscaled numeric features. All nominal categories use one-hot encoding with rare-category grouping and unknown-category handling.", "- Reported fit time is one final fit on the training partition; CV time is separate. Prediction latency is measured on the complete holdout batch and divided by row count; it is not single-request cold-start latency.", "- The datasets combine differing sources and include source-specific price distributions. Grouping by vehicle name reduces name leakage, but does not replace source-held-out or time-based evaluation.", "- Fixed hyperparameters keep this comparison reproducible. A later tuning study should use nested/grouped CV and retain an untouched final test set.", "", "## Files", "", f"- `preprocessed_model_comparison.csv`: consolidated metrics and timing.\n- `preprocessed_model_cv_scores.csv`: per-fold validation metrics.\n- `preprocessed_used_car_price_model.joblib`: selected fitted preprocessing + regression pipeline.\n- `preprocessed_model_metadata.json`: schema, split strategy, and selected model.", ""]
    REPORT_FILE.write_text("\n".join(rows),encoding="utf-8")


if __name__ == "__main__":
    main()
