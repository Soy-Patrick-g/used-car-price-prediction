"""Reusable validation and prediction operations for the Streamlit app."""
from __future__ import annotations
import numpy as np
import pandas as pd

MODEL_INPUTS = ["Car_Name", "Kms_Driven", "Fuel_Type", "Seller_Type", "Transmission", "Owner", "Vehicle_Age"]


def validate_vehicle(payload: dict, reference_year: int) -> tuple[pd.DataFrame, list[str]]:
    errors=[]
    try:
        year=int(payload["Year"]); kms=int(payload["Kms_Driven"])
    except (TypeError,ValueError,KeyError):
        return pd.DataFrame(), ["Enter a valid manufacturing year and mileage."]
    if year < 1980 or year > reference_year:
        errors.append(f"Manufacturing year must be between 1980 and {reference_year}.")
    if kms < 0 or kms > 1_000_000:
        errors.append("Mileage must be between 0 and 1,000,000 km.")
    if errors: return pd.DataFrame(), errors
    frame=pd.DataFrame([{
        "Car_Name":str(payload["Car_Name"]).strip(),
        "Kms_Driven":kms,
        "Fuel_Type":str(payload["Fuel_Type"]),
        "Seller_Type":str(payload["Seller_Type"]),
        "Transmission":str(payload["Transmission"]),
        "Owner":str(payload["Owner"]),
        "Vehicle_Age":reference_year-year,
    }],columns=MODEL_INPUTS)
    if not frame.loc[0,"Car_Name"]: errors.append("Choose a vehicle model.")
    return frame,errors


def predict_models(models: dict, frame: pd.DataFrame) -> dict[str,float]:
    predictions={}
    for name,model in models.items():
        value=float(np.asarray(model.predict(frame)).reshape(-1)[0])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} returned an invalid price estimate.")
        predictions[name]=value
    return predictions


def explain_prediction(model, frame: pd.DataFrame, max_rows: int = 1) -> pd.DataFrame:
    """Return TreeSHAP contributions aggregated back to raw input fields."""
    import shap
    pipeline=getattr(model,"regressor_",model)
    if not hasattr(pipeline,"named_steps") or "feature_engineering" not in pipeline.named_steps:
        raise TypeError("Prediction explanations require a fitted project pipeline.")
    engineered=pipeline.named_steps["feature_engineering"].transform(frame.iloc[:max_rows])
    transformed=pipeline.named_steps["preprocessor"].transform(engineered)
    if hasattr(transformed,"toarray"): transformed=transformed.toarray()
    names=pipeline.named_steps["preprocessor"].get_feature_names_out()
    explainer=shap.TreeExplainer(pipeline.named_steps["regressor"])
    values=np.asarray(explainer.shap_values(transformed))
    if values.ndim==3: values=values[:,:,0]
    contributions=[]
    for i,name in enumerate(names):
        raw_name=str(name).split("__",1)[-1]
        if raw_name.startswith("Car_Name_"): raw_name="Vehicle model"
        elif raw_name.startswith("Fuel_Type_"): raw_name="Fuel type"
        elif raw_name.startswith("Transmission_"): raw_name="Transmission"
        elif raw_name.startswith("Seller_Type_"): raw_name="Seller type"
        elif raw_name.startswith("Owner_"): raw_name="Previous owners"
        elif raw_name=="Vehicle_Age": raw_name="Vehicle age"
        elif raw_name=="Kms_Driven": raw_name="Mileage"
        elif raw_name=="Km_Per_Year": raw_name="Mileage per year"
        elif raw_name=="Age_Mileage_Interaction": raw_name="Age and mileage interaction"
        contributions.append((raw_name,float(values[0,i])))
    result=pd.DataFrame(contributions,columns=["Factor","Contribution_INR"]).groupby("Factor",as_index=False).Contribution_INR.sum()
    return result.sort_values("Contribution_INR",key=lambda values:values.abs(),ascending=False)
