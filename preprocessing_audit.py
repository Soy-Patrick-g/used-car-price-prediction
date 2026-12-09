"""Run leakage-safe preprocessing diagnostics on the EDA-harmonized data.

Run `python eda/perform_eda.py` first, then `python preprocessing_audit.py`.
All learned preprocessing and feature-selection diagnostics use only the grouped
training partition. Original CSVs are read-only and never overwritten.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import RFE, mutual_info_regression, VarianceThreshold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from scipy.stats import skew

from used_car_preprocessing import (
    CORE_CATEGORICAL, CORE_NUMERIC, SPEC_CATEGORICAL, SPEC_NUMERIC,
    UsedCarFeatureEngineer, build_pipeline, build_preprocessor, is_two_wheeler, wrap_log_target,
)

ROOT = Path(__file__).resolve().parent
SOURCE_FILE = ROOT / "reports" / "eda" / "harmonized_core_data.csv"
OUT = ROOT / "reports" / "preprocessing"
REFERENCE_YEAR = 2026
RAW_INPUTS = ["Car_Name", "Kms_Driven", "Fuel_Type", "Seller_Type", "Transmission", "Owner", "Vehicle_Age"]


def imputation_comparison(data):
    spec = data[data.Source.isin(["car_details_v3.csv", "car_details_v4.csv"])].copy()
    spec["Engine_CC"] = pd.to_numeric(spec.Engine_CC, errors="coerce")
    values = spec.Engine_CC.dropna()
    rows = []
    for name, value, note in [
        ("mean", values.mean(), "Sensitive to the right tail; candidate benchmark"),
        ("median", values.median(), "Robust to skew and high-capacity extremes; selected numeric imputation"),
        ("mode", values.mode().iloc[0], "Discrete-value baseline; may overconcentrate common engine sizes"),
    ]:
        rows.append({"feature": "Engine_CC in v3+v4 only", "strategy": name,
                     "nonmissing_n": int(len(values)), "missing_n": int(spec.Engine_CC.isna().sum()),
                     "missing_pct": float(spec.Engine_CC.isna().mean()*100),
                     "imputed_value": float(value), "observed_skew": float(values.skew()), "reason": note})
    for col in CORE_CATEGORICAL:
        vals = data[col].dropna().astype(str)
        mode = vals.mode().iloc[0] if len(vals) else ""
        rows.append({"feature": col, "strategy": "mode (most_frequent)",
                     "nonmissing_n": int(len(vals)), "missing_n": int(data[col].isna().sum()),
                     "missing_pct": float(data[col].isna().mean()*100), "imputed_value": mode,
                     "observed_skew": np.nan,
                     "reason": "Core category is complete in this sample; mode is a fold-fitted fallback only"})
    pd.DataFrame(rows).to_csv(OUT / "imputation_strategy_comparison.csv", index=False)
    return spec


def summarize_before_after(data, X_train, engineered, transformed, names, y_train):
    records = [
        {"stage": "Harmonized input (car scope)", "rows": len(data), "columns": len(data.columns),
         "missing_cells": int(data.isna().sum().sum()), "representation": "canonical pandas frame including target/source"},
        {"stage": "Model input before feature engineering", "rows": len(X_train), "columns": len(X_train.columns),
         "missing_cells": int(X_train.isna().sum().sum()), "representation": "grouped training partition only"},
        {"stage": "Engineered model input (train partition)", "rows": len(engineered), "columns": len(engineered.columns),
         "missing_cells": int(engineered.isna().sum().sum()), "representation": "derived age, annual mileage, interaction, owner count"},
        {"stage": "Linear encoded matrix (train partition)", "rows": transformed.shape[0], "columns": transformed.shape[1],
         "missing_cells": 0, "representation": "fold-fitted imputation, one-hot, log1p and scaling"},
    ]
    pd.DataFrame(records).to_csv(OUT / "preprocessing_before_after.csv", index=False)
    values=[]
    for col in ["Vehicle_Age", "Kms_Driven", "Km_Per_Year", "Age_Mileage_Interaction", "Owner_Count"]:
        series=pd.to_numeric(engineered[col],errors="coerce").dropna()
        values.append({"feature":col,"train_n":len(series),"mean":series.mean(),"median":series.median(),"std":series.std(),"skew":skew(series) if len(series)>2 else np.nan})
    pd.DataFrame(values).to_csv(OUT / "engineered_numeric_summary.csv", index=False)
    comparison=[]
    for col in ["Kms_Driven","Km_Per_Year","Vehicle_Age","Age_Mileage_Interaction","Owner_Count"]:
        series=pd.to_numeric(engineered[col],errors="coerce").dropna()
        if len(series):
            comparison.append({"feature":col,"raw_skew":float(skew(series)),"log1p_skew":float(skew(np.log1p(series.clip(lower=0)))),"log1p_applied_in_linear_pipeline":col in {"Kms_Driven","Km_Per_Year"},"linear_transform":"log1p then StandardScaler" if col in {"Kms_Driven","Km_Per_Year"} else "StandardScaler"})
    comparison.append({"feature":"Selling_Price target","raw_skew":float(skew(y_train)),"log1p_skew":float(skew(np.log1p(y_train))),"log1p_applied_in_linear_pipeline":False,"linear_transform":"target retained in INR; optional TransformedTargetRegressor wrapper"})
    pd.DataFrame(comparison).to_csv(OUT / "numeric_transform_comparison.csv", index=False)


def feature_selection_reports(engineered, X_transformed, feature_names, y_train):
    # Correlation: numeric-only and descriptive; no automatic dropping.
    numeric = engineered[CORE_NUMERIC].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.fillna(numeric.median())
    corr = numeric.assign(Target_INR=y_train.to_numpy()).corr(method="spearman")["Target_INR"].drop("Target_INR")
    corr.rename("spearman_rho_with_target").to_csv(OUT / "feature_correlation_screen.csv")

    # Mutual information on raw feature columns. Factorized categories are declared discrete,
    # so their integer labels do not impose an ordinal relationship.
    mi_columns = CORE_NUMERIC + CORE_CATEGORICAL
    mi_frame = engineered[mi_columns].copy()
    discrete=[]; arrays=[]
    for col in mi_columns:
        if col in CORE_CATEGORICAL:
            codes, _ = pd.factorize(mi_frame[col].fillna("Unknown").astype(str), sort=True)
            arrays.append(codes.astype(float)); discrete.append(True)
        else:
            series=pd.to_numeric(mi_frame[col],errors="coerce")
            arrays.append(series.fillna(series.median()).to_numpy(float)); discrete.append(False)
    matrix=np.column_stack(arrays)
    mi=mutual_info_regression(matrix, np.log1p(y_train.to_numpy(float)), discrete_features=np.asarray(discrete), random_state=42)
    pd.DataFrame({"feature":mi_columns,"mutual_information_log_price":mi,"discrete_feature":discrete}).sort_values("mutual_information_log_price",ascending=False).to_csv(OUT/"feature_mutual_information.csv",index=False)

    # Variance diagnostics on fitted one-hot and numeric features; rare-category grouping
    # occurs before this step. Threshold is diagnostic only, not used to discard features.
    if hasattr(X_transformed,"toarray"):
        means=np.asarray(X_transformed.mean(axis=0)).ravel()
        squares=np.asarray(X_transformed.multiply(X_transformed).mean(axis=0)).ravel()
        variances=np.maximum(squares-means**2,0)
    else:
        variances=np.var(X_transformed,axis=0)
    variance_df=pd.DataFrame({"encoded_feature":feature_names,"variance":variances})
    variance_df.sort_values("variance").to_csv(OUT/"encoded_feature_variance.csv",index=False)
    selector=VarianceThreshold(threshold=1e-4)
    selector.fit(X_transformed)
    (OUT/"variance_screen_summary.json").write_text(json.dumps({"threshold":1e-4,"features_before":len(feature_names),"features_above_threshold":int(selector.get_support().sum()),"features_flagged_low_variance":int((~selector.get_support()).sum()),"applied_to_deployment_pipeline":False},indent=2),encoding="utf-8")

    # RFE and model importance operate only on training data. RFE is encoded-column
    # selection; importance is an exploratory ranking, not a causal effect.
    count=min(30,X_transformed.shape[1])
    rfe=RFE(Ridge(alpha=10.0),n_features_to_select=count,step=0.2)
    rfe.fit(X_transformed,y_train)
    pd.DataFrame({"encoded_feature":feature_names,"rfe_rank":rfe.ranking_,"selected":rfe.support_}).sort_values(["selected","rfe_rank"],ascending=[False,True]).to_csv(OUT/"rfe_feature_ranking.csv",index=False)
    forest=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=3,max_features=0.8,n_jobs=-1,random_state=42)
    forest.fit(X_transformed,y_train)
    pd.DataFrame({"encoded_feature":feature_names,"extra_trees_importance":forest.feature_importances_}).sort_values("extra_trees_importance",ascending=False).to_csv(OUT/"model_feature_importance.csv",index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if not SOURCE_FILE.exists():
        raise FileNotFoundError("Run `python eda/perform_eda.py` before preprocessing_audit.py")
    data=pd.read_csv(SOURCE_FILE)
    bike_mask=data.Source.eq("car_data_301.csv") & data.Car_Name.map(is_two_wheeler)
    excluded=int(bike_mask.sum())
    data=data.loc[~bike_mask].copy().reset_index(drop=True)
    data["Engine_CC"]=pd.to_numeric(data["Engine_CC"],errors="coerce")

    # A grouped holdout prevents the same exact vehicle name crossing partitions.
    X=data[RAW_INPUTS].copy(); y=pd.to_numeric(data.Price_INR)
    groups=data.Car_Name.fillna("Unknown").astype(str).str.casefold()
    splitter=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42)
    train_idx,test_idx=next(splitter.split(X,y,groups))
    X_train,y_train=X.iloc[train_idx],y.iloc[train_idx]
    imputation_comparison(data.iloc[train_idx].copy())

    feature_engineer=UsedCarFeatureEngineer(reference_year=REFERENCE_YEAR,include_specs=False)
    engineered=feature_engineer.fit_transform(X_train)
    preprocessor=build_preprocessor(model_family="linear",include_specs=False,numeric_imputation="median",min_category_frequency=10)
    transformed=preprocessor.fit_transform(engineered)
    feature_names=preprocessor.get_feature_names_out()
    summarize_before_after(data,X_train,engineered,transformed,feature_names,y_train)
    feature_selection_reports(engineered,transformed,feature_names,y_train)
    X_test,y_test=X.iloc[test_idx],y.iloc[test_idx]
    target_scores=[]
    for transformed_target in [False,True]:
        estimator=build_pipeline(Ridge(alpha=10.0),model_family="linear",include_specs=False,numeric_imputation="median",min_category_frequency=10)
        if transformed_target: estimator=wrap_log_target(estimator)
        estimator.fit(X_train,y_train)
        prediction=estimator.predict(X_test)
        target_scores.append({"target_transform":"log1p + inverse expm1" if transformed_target else "none (INR)","train_rows":len(X_train),"test_rows":len(X_test),"MAE_INR":mean_absolute_error(y_test,prediction),"RMSE_INR":mean_squared_error(y_test,prediction)**.5,"R2":r2_score(y_test,prediction)})
    pd.DataFrame(target_scores).to_csv(OUT/"target_transform_holdout_comparison.csv",index=False)

    # Manufacturer is explicit only in v4; avoid using missing Make as a source proxy.
    spec=data[data.Source.eq("car_details_v4.csv")].copy()
    spec["Make"]=spec["Make"].fillna("Unknown")
    spec_X=spec[["Car_Name","Kms_Driven","Fuel_Type","Seller_Type","Transmission","Owner","Vehicle_Age","Make","Engine_CC"]]
    spec_y=spec.Price_INR
    spec_groups=spec.Car_Name.fillna("Unknown").astype(str).str.casefold()
    idx,spec_test_idx=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42).split(spec_X,spec_y,spec_groups))
    spec_train=spec_X.iloc[idx]
    spec_test=spec_X.iloc[spec_test_idx]
    spec_y_train,spec_y_test=spec_y.iloc[idx],spec_y.iloc[spec_test_idx]
    spec_engineer=UsedCarFeatureEngineer(reference_year=REFERENCE_YEAR,include_specs=True)
    spec_engineered=spec_engineer.fit_transform(spec_train)
    spec_prep=build_preprocessor("tree",include_specs=True,numeric_imputation="median",min_category_frequency=10)
    spec_matrix=spec_prep.fit_transform(spec_engineered)
    imputation_scores=[]
    for strategy in ["mean","median","most_frequent"]:
        candidate=build_pipeline(Ridge(alpha=10.0),model_family="linear",include_specs=True,numeric_imputation=strategy,min_category_frequency=10)
        candidate.fit(spec_train,spec_y_train)
        pred=candidate.predict(spec_test)
        imputation_scores.append({"numeric_imputation":strategy,"evaluation":"v4 grouped holdout; INR scale","train_rows":len(spec_train),"test_rows":len(spec_test),"MAE_INR":mean_absolute_error(spec_y_test,pred),"RMSE_INR":mean_squared_error(spec_y_test,pred)**.5,"R2":r2_score(spec_y_test,pred)})
    pd.DataFrame(imputation_scores).to_csv(OUT/"imputation_holdout_comparison.csv",index=False)
    with (OUT/"preprocessing_summary.json").open("w",encoding="utf-8") as f:
        json.dump({"input_rows_after_core_cleaning":int(len(pd.read_csv(SOURCE_FILE))),"passenger_car_rows":int(len(data)),"excluded_two_wheeler_rows":excluded,"grouped_training_rows":int(len(X_train)),"grouped_test_rows":int(len(test_idx)),"raw_input_feature_count":len(RAW_INPUTS),"engineered_core_column_count":len(engineered.columns),"linear_encoded_train_features":int(transformed.shape[1]),"v4_spec_rich_rows":int(len(spec)),"v4_spec_rich_encoded_train_features":int(spec_matrix.shape[1]),"source_feature_used_in_model":False,"numeric_imputation":"median with missingness indicators","categorical_imputation":"most_frequent; one-hot encoding fitted per training fold","rare_category_min_frequency":10,"scaler":"StandardScaler for linear models only","outlier_policy":"flag for review; no automatic clipping/removal beyond car-scope filtering and invalid core values"},f,indent=2)
    write_report(len(data),excluded,len(X_train),len(test_idx),transformed.shape[1],len(spec),len(spec_train),y,feature_names,imputation_scores,target_scores)
    print(f"Passenger-car rows: {len(data):,}; training rows: {len(X_train):,}; encoded linear features: {transformed.shape[1]:,}; v4 spec-rich rows: {len(spec):,}")


def write_report(n,excluded,n_train,n_test,n_encoded,n_spec,n_spec_train,y,feature_names,imputation_scores,target_scores):
    report=f'''# Preprocessing and Feature Engineering Pipeline

## Reproducible execution

1. `python eda/perform_eda.py`
2. `python preprocessing_audit.py`
3. `python used_car_price_model.py` to run model selection with the integrated core pipeline.

The original CSVs under `data/raw/` are read only. EDA's harmonized output is retained separately. The passenger-car modeling frame contains **{n:,} rows** after the explicit two-wheeler scope filter; **{excluded}** motorcycles/scooters from the 301-row file are excluded only from the modeling derivative. The grouped audit split contains {n_train:,} training and {n_test:,} holdout rows. No learned preprocessing is fitted on the holdout.

## Before and after

The input frame uses seven prediction-time fields: vehicle name, mileage, fuel, seller, transmission, owner, and age. Feature engineering adds owner count, annual mileage, and a log-age × log-mileage interaction. The training-fold fitted linear preprocessor then imputes, transforms and scales numeric columns and one-hot encodes nominal columns, producing {n_encoded:,} encoded training features. See `preprocessing_before_after.csv`, `engineered_numeric_summary.csv`, and `numeric_transform_comparison.csv` for row/column counts, numeric summaries, and raw versus log1p skew.

## Decisions and rationale

### Missing values and imputation

Core input variables were complete in the accepted data. Imputation is still included inside each training pipeline for production robustness. Numeric fields use median imputation plus missing indicators; categorical fields use most-frequent imputation. Engine displacement is available only in v3/v4 and is absent for about one-third of the pooled frame because the other sources do not contain that field. The v4 manufacturer/specification diagnostic retains its 80 missing engine values and imputes within its training partition with a missingness indicator. Within v3/v4, missing specifications are low (about 3%), and the imputation comparison table reports training-partition mean, median, mode, and skew. Median is selected for continuous engine capacity because the measured distribution is right-skewed and high-capacity vehicles make the mean less robust. KNN/iterative imputation is not justified by the small within-source missing fraction and source-dependent missingness; it could create synthetic specifications without better evidence.

Categorical core fields are complete in this snapshot, so mode imputation is a pipeline fallback, not a claim that missing categories were observed. The normalized owner count is ordinal (0, 1, 2, 3+ previous owners); special values such as test-drive and unregistered cars remain categorical and are not coerced into an ordinal count.

### Encoding

Fuel, seller, transmission, vehicle name, owner label, manufacturer, and engine class are nominal in the model. They use one-hot encoding with `handle_unknown='ignore'` and minimum category frequency 10, fitted separately in each training fold. This limits rare model-name expansion and handles unseen labels. Owner count is kept as a separate ordered numeric feature because its levels have an actual order. It is never integer-coded as an unordered make/fuel/transmission field.

### Numeric transformations, scaling and target skew

The EDA measured mileage skewness of 11.49, engine-capacity skewness of 1.53, and target-price skewness of 9.34. Linear models apply `log1p` to mileage and mileage/year, then standardize numeric features. Other numeric features are standardized. Tree models keep raw numeric values and do not scale them. The core training script compares raw-target and log1p-target Ridge candidates under grouped cross-validation. On the diagnostic holdout, log1p reduced MAE from about ₹357,704 to ₹281,650 while RMSE was nearly unchanged and slightly higher (about ₹888,490 to ₹891,560). This favors log-target for absolute error on this one split, but final selection follows grouped cross-validation. Predictions are inverse-transformed and scored in INR.

### Engine and manufacturer features

`Vehicle_Age` is retained from the training reference year. Annual mileage is kilometres divided by max(age, 1), avoiding division by zero. The interaction is `log1p(age) × log1p(km)`, which allows age-related depreciation to vary with use while dampening the extreme mileage tail. Engine categories use explicit bins: ≤1,200 cc, 1,201–1,600 cc, 1,601–2,500 cc, and >2,500 cc; missing engine values are marked `Unknown`. These categories and numeric cc are available in the spec-rich option, not the core all-source model. Manufacturer is explicit only in v4, so the manufacturer-plus-specification diagnostic is v4-only rather than allowing missing Make in v3 to act as a source proxy.

### Outliers and feature selection

No price or mileage IQR fence is used to automatically delete or clip records. EDA flags are retained for manual review; the Ferrari/Lamborghini high-price examples are plausible luxury listings, whereas million-kilometre odometers deserve verification. `Car_Name` remains in the core pipeline because model identity is commercially predictive, but min-frequency grouping and grouped validation reduce direct memorization risk.

The audit produces Spearman correlation, mutual information, encoded variance, RFE, and Extra Trees importance reports using the training partition only. They are diagnostic rankings, not an automatic feature deletion rule. Correlated engineered features (age, annual mileage, interaction) are expected; compare ablation models with grouped cross-validation before dropping them. Categorical MI uses factorized labels explicitly marked discrete, avoiding false ordinal distances.

## Leakage controls

The train/holdout split is grouped by normalized vehicle name. The feature transformer and `ColumnTransformer` are inside the sklearn `Pipeline`; every imputer, encoder, rare-category rule, and scaler is fitted only inside each CV training fold. The `Source` column is retained for auditing and grouping analysis but excluded from predictors. Exact repeated core observations were deduplicated upstream. No listing dates exist, so temporal validation cannot be performed with the supplied data.

## Generated diagnostics

- `preprocessing_before_after.csv`: raw, engineered and encoded sizes.
- `imputation_strategy_comparison.csv`: mean/median/mode values and missingness.
- `engineered_numeric_summary.csv`, `numeric_transform_comparison.csv`: engineered numeric profiles and raw/log1p skew comparisons.
- `feature_correlation_screen.csv`, `feature_mutual_information.csv`.
- `encoded_feature_variance.csv`, `variance_screen_summary.json`.
- `rfe_feature_ranking.csv`, `model_feature_importance.csv`.
- `preprocessing_summary.json`: pipeline and split settings.
'''
    imputation_table="\n### Numeric imputation sensitivity (v4 grouped holdout)\n\nMean, median, and most-frequent numeric imputations were compared on the same grouped split. All preprocessing was fitted on the training partition; the holdout scores are diagnostic sensitivity results, not a final model benchmark.\n\n| Imputation | MAE (INR) | RMSE (INR) | R² |\n|---|---:|---:|---:|\n"
    for row in imputation_scores:
        imputation_table += f"| {row['numeric_imputation']} | {row['MAE_INR']:,.0f} | {row['RMSE_INR']:,.0f} | {row['R2']:.3f} |\n"
    imputation_table += "\nThe three INR MAEs differ by less than ₹600 on this split (against roughly ₹869k MAE), so the small numeric difference is not meaningful evidence to prefer mode. Median remains the robust default for a right-skewed continuous engine measure.\n"
    report=report.replace("### Encoding",imputation_table+"\n### Encoding")
    target_table="\n### Target transformation sensitivity\n\nRaw and log1p target models were compared on the same grouped holdout, with predictions inverse-transformed and scored in INR. This is a diagnostic sensitivity result, not the final tuned model benchmark.\n\n| Target transform | MAE (INR) | RMSE (INR) | R² |\n|---|---:|---:|---:|\n"
    for row in target_scores:
        target_table += f"| {row['target_transform']} | {row['MAE_INR']:,.0f} | {row['RMSE_INR']:,.0f} | {row['R2']:.3f} |\n"
    report=report.replace("### Engine and manufacturer features",target_table+"\n### Engine and manufacturer features")
    report=report.replace("- `imputation_strategy_comparison.csv`: mean/median/mode values and missingness.", "- `imputation_strategy_comparison.csv`, `imputation_holdout_comparison.csv`: imputation statistics and grouped holdout sensitivity.")
    report=report.replace("- `feature_correlation_screen.csv`, `feature_mutual_information.csv`.", "- `target_transform_holdout_comparison.csv`: raw versus log1p target models evaluated in INR.\n- `feature_correlation_screen.csv`, `feature_mutual_information.csv`.")
    (OUT/"preprocessing_report.md").write_text(report,encoding="utf-8")


if __name__ == "__main__":
    main()
