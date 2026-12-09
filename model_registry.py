"""Versioned, cached loading for prediction-ready project model artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent
EXPECTED_SCHEMA = 4


def read_metadata(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Model metadata not found: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("artifact_schema_version") != EXPECTED_SCHEMA:
        raise RuntimeError(f"Unsupported model metadata schema in {path.name}")
    return data


def load_app_assets():
    """Load primary and comparative pipelines once per Streamlit process."""
    metadata = read_metadata(BASE_DIR / "preprocessed_model_metadata.json")
    model_path = BASE_DIR / metadata.get("model_file", "")
    model = joblib.load(model_path)
    if not hasattr(model, "predict"):
        raise TypeError("Selected model artifact does not expose predict().")
    artifacts = {"Selected model": model}

    tuned_path = BASE_DIR / "reports" / "optimization" / "best_tuned_model.joblib"
    ensemble_path = BASE_DIR / "reports" / "ensembles" / "best_ensemble.joblib"
    if tuned_path.exists():
        artifacts["Tuned Gradient Boosting"] = joblib.load(tuned_path)
    if ensemble_path.exists():
        ensemble = joblib.load(ensemble_path)
        if hasattr(ensemble, "predict"):
            artifacts["Weighted ensemble"] = ensemble
    return model, artifacts, metadata


def pipeline_categories(model) -> dict[str, list[str]]:
    """Extract the actual fitted categories used by the model form."""
    pipeline = getattr(model, "regressor_", model)
    if not hasattr(pipeline, "named_steps") or "preprocessor" not in pipeline.named_steps:
        raise TypeError("Expected a fitted Scikit-learn preprocessing pipeline.")
    pre = pipeline.named_steps["preprocessor"]
    cat = pre.named_transformers_.get("categorical")
    encoder = cat.named_steps.get("onehot") if cat is not None else None
    if encoder is None or not hasattr(encoder, "categories_"):
        raise RuntimeError("Fitted category encoder was not found.")
    columns = ["Car_Name", "Fuel_Type", "Seller_Type", "Transmission", "Owner"]
    return {name: sorted(map(str, levels)) for name, levels in zip(columns, encoder.categories_)}
