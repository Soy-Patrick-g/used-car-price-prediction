"""Leakage-safe preprocessing and feature engineering for used-car regressors.

Expected input is a pandas DataFrame with the project's canonical columns:
Car_Name, Vehicle_Age (or Year), Kms_Driven, Fuel_Type, Seller_Type,
Transmission, Owner, and optional Make / Engine_CC.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


CORE_CATEGORICAL = ["Car_Name", "Fuel_Type", "Seller_Type", "Transmission", "Owner"]
CORE_NUMERIC = ["Vehicle_Age", "Kms_Driven", "Km_Per_Year", "Age_Mileage_Interaction", "Owner_Count"]
SPEC_CATEGORICAL = ["Make", "Engine_Category"]
SPEC_NUMERIC = ["Engine_CC"]


def _owner_map(value):
    text = "" if pd.isna(value) else str(value).strip().casefold()
    aliases = {
        "0": "0 Previous Owners", "first": "0 Previous Owners", "first owner": "0 Previous Owners",
        "1": "1 Previous Owner", "second": "1 Previous Owner", "second owner": "1 Previous Owner",
        "2": "2 Previous Owners", "third": "2 Previous Owners", "third owner": "2 Previous Owners",
        "3": "3+ Previous Owners", "fourth": "3+ Previous Owners", "fourth owner": "3+ Previous Owners",
        "fourth & above owner": "3+ Previous Owners", "4 or more": "3+ Previous Owners",
        "0 previous owners": "0 Previous Owners", "1 previous owner": "1 Previous Owner",
        "2 previous owners": "2 Previous Owners", "3+ previous owners": "3+ Previous Owners",
        "test drive car": "Test Drive Car", "unregistered car": "UnRegistered Car",
    }
    return aliases.get(text, "Unknown")


def _numeric_owner(value):
    return {"0 Previous Owners": 0.0, "1 Previous Owner": 1.0,
            "2 Previous Owners": 2.0, "3+ Previous Owners": 3.0}.get(value, np.nan)


def _canon_nominal(series):
    return series.astype("string").str.strip().replace({"": pd.NA}).fillna("Unknown").astype(str)


class UsedCarFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic transforms; no population statistics are learned here."""

    def __init__(self, reference_year: int = 2026, include_specs: bool = False):
        self.reference_year = reference_year
        self.include_specs = include_specs

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        out = frame.copy()
        if "Vehicle_Age" not in out:
            out["Vehicle_Age"] = self.reference_year - pd.to_numeric(out["Year"], errors="coerce")
        out["Vehicle_Age"] = pd.to_numeric(out["Vehicle_Age"], errors="coerce").clip(lower=0)
        out["Kms_Driven"] = pd.to_numeric(out["Kms_Driven"], errors="coerce").clip(lower=0)
        out["Car_Name"] = _canon_nominal(out["Car_Name"])
        for column in ["Fuel_Type", "Seller_Type", "Transmission"]:
            out[column] = _canon_nominal(out[column])

        out["Owner"] = out["Owner"].map(_owner_map)
        out["Owner_Count"] = out["Owner"].map(_numeric_owner).astype(float)
        age_denominator = out["Vehicle_Age"].clip(lower=1)
        out["Km_Per_Year"] = out["Kms_Driven"] / age_denominator
        # Log product captures accumulated exposure while limiting scale from extreme odometer values.
        out["Age_Mileage_Interaction"] = np.log1p(out["Vehicle_Age"]) * np.log1p(out["Kms_Driven"])

        if "Engine_CC" in out:
            out["Engine_CC"] = pd.to_numeric(out["Engine_CC"], errors="coerce")
            out["Engine_Category"] = pd.cut(
                out["Engine_CC"], bins=[0, 1200, 1600, 2500, np.inf],
                labels=["Up to 1200 cc", "1201–1600 cc", "1601–2500 cc", "Over 2500 cc"],
                include_lowest=True,
            ).astype("string").fillna("Unknown").astype(str)
        if "Make" in out:
            out["Make"] = _canon_nominal(out["Make"])
        if not self.include_specs:
            out = out.drop(columns=[c for c in ["Make", "Engine_CC", "Engine_Category"] if c in out])
        return out

    def get_feature_names_out(self, input_features=None):
        names = list(input_features if input_features is not None else self.feature_names_in_)
        for c in ["Owner_Count", "Km_Per_Year", "Age_Mileage_Interaction"]:
            if c not in names: names.append(c)
        if self.include_specs:
            for c in ["Engine_Category"]:
                if c not in names: names.append(c)
        return np.asarray(names, dtype=object)


def build_preprocessor(model_family: str = "linear", include_specs: bool = False,
                       numeric_imputation: str = "median", min_category_frequency: int = 10,
                       force_dense: bool = False):
    """Create model-appropriate preprocessing; fit only inside estimator pipelines.

    Linear models receive log1p transforms for right-skewed numeric predictors and
    standard scaling. Tree models retain raw numeric scales and do not require scaling.
    Nominal columns always use one-hot encoding; only owner count is ordinal numeric.
    """
    if model_family not in {"linear", "tree"}:
        raise ValueError("model_family must be 'linear' or 'tree'")
    cats = list(CORE_CATEGORICAL) + (list(SPEC_CATEGORICAL) if include_specs else [])
    numeric = list(CORE_NUMERIC) + (list(SPEC_NUMERIC) if include_specs else [])
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=min_category_frequency)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", enc),
    ])
    if model_family == "linear":
        skewed = ["Kms_Driven", "Km_Per_Year"] + (list(SPEC_NUMERIC) if include_specs else [])
        regular = [c for c in numeric if c not in skewed]
        transformers = [
            ("log_numeric", Pipeline([
                ("imputer", SimpleImputer(strategy=numeric_imputation, add_indicator=True)),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), skewed),
            ("scaled_numeric", Pipeline([
                ("imputer", SimpleImputer(strategy=numeric_imputation, add_indicator=True)),
                ("scale", StandardScaler()),
            ]), regular),
            ("categorical", categorical_pipe, cats),
        ]
    else:
        transformers = [
            ("numeric", SimpleImputer(strategy=numeric_imputation, add_indicator=True), numeric),
            ("categorical", categorical_pipe, cats),
        ]
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True,
                             sparse_threshold=0.0 if force_dense else 0.3)


def build_pipeline(regressor, model_family: str = "linear", include_specs: bool = False,
                   numeric_imputation: str = "median", min_category_frequency: int = 10,
                   force_dense: bool = False):
    """Return a deployable sklearn Pipeline whose fit owns all learned preprocessing."""
    return Pipeline([
        ("feature_engineering", UsedCarFeatureEngineer(include_specs=include_specs)),
        ("preprocessor", build_preprocessor(model_family, include_specs, numeric_imputation,
                                             min_category_frequency, force_dense)),
        ("regressor", regressor),
    ])


def wrap_log_target(estimator):
    """Optional log1p target wrapper; scores must be computed after inverse transform in INR."""
    return TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)


def is_two_wheeler(name: str) -> bool:
    """Scope filter used only on the mixed 301-row source; original CSV is untouched."""
    return bool(re.search(r"(?i)\b(bajaj|yamaha|tvs|ktm|hero|royal enfield|hyosung|um renegade)\b|activa", str(name)))
