"""
FastAPI service for diabetes readmission prediction.
"""

import pickle
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from data_processing import clean_data, engineer_features, prepare_features

app = FastAPI(title="Diabetes Readmission Prediction API", version="1.0.0")

# Load model artifacts
try:
    model = joblib.load("readmission_model.pkl")
    scaler = joblib.load("feature_scaler.pkl")
    with open("feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    with open("label_encoder_race.pkl", "rb") as f:
        le_race = pickle.load(f)
    print("Model artifacts loaded successfully")
except FileNotFoundError as e:
    print(f"Warning: Model artifacts not found: {e}")
    print("Please run train_model.py first")
    model = None
    scaler = None
    feature_names = None
    le_race = None


class EncounterRequest(BaseModel):
    """Request model for a single encounter."""

    encounter_id: int
    patient_nbr: int
    race: str = Field(
        ..., description="Race: Caucasian, AfricanAmerican, Hispanic, Asian, Other, Unknown"
    )
    gender: str = Field(..., description="Gender: Male, Female, Unknown/Invalid")
    age: str = Field(..., description="Age group: [0-10), [10-20), ..., [90-100)")
    admission_type_id: int
    discharge_disposition_id: int
    admission_source_id: int
    time_in_hospital: int
    num_lab_procedures: int
    num_procedures: int
    num_medications: int
    number_diagnoses: int
    number_outpatient: int = 0
    number_emergency: int = 0
    number_inpatient: int = 0
    payer_code: Optional[str] = "?"
    medical_specialty: Optional[str] = "?"
    max_glu_serum: Optional[str] = None
    A1Cresult: Optional[str] = None
    change: str = Field(..., description="Change: No, Ch")
    diabetesMed: str = Field(..., description="DiabetesMed: Yes, No")
    # Medication fields (optional, default to 'No')
    metformin: str = "No"
    repaglinide: str = "No"
    nateglinide: str = "No"
    chlorpropamide: str = "No"
    glimepiride: str = "No"
    acetohexamide: str = "No"
    glipizide: str = "No"
    glyburide: str = "No"
    tolbutamide: str = "No"
    pioglitazone: str = "No"
    rosiglitazone: str = "No"
    acarbose: str = "No"
    miglitol: str = "No"
    troglitazone: str = "No"
    tolazamide: str = "No"
    examide: str = "No"
    citoglipton: str = "No"
    insulin: str = "No"
    glyburide_metformin: str = "No"
    glipizide_metformin: str = "No"
    glimepiride_pioglitazone: str = "No"
    metformin_rosiglitazone: str = "No"
    metformin_pioglitazone: str = "No"
    # Diagnosis codes (optional)
    diag_1: Optional[str] = None
    diag_2: Optional[str] = None
    diag_3: Optional[str] = None


class PredictionResponse(BaseModel):
    """Response model for predictions."""

    encounter_id: int
    readmission_risk: float = Field(
        ..., description="Probability of readmission within 30 days (0-1)"
    )
    prediction: int = Field(
        ..., description="Binary prediction: 1 = readmission, 0 = no readmission"
    )
    risk_level: str = Field(..., description="Risk level: Low, Medium, High")


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions."""

    encounters: List[EncounterRequest]


def process_encounter(encounter: EncounterRequest) -> pd.DataFrame:
    """Convert encounter request to DataFrame format for processing."""
    # Create a DataFrame row matching the expected format
    data = {
        "encounter_id": encounter.encounter_id,
        "patient_nbr": encounter.patient_nbr,
        "race": encounter.race,
        "gender": encounter.gender,
        "age": encounter.age,
        "admission_type_id": encounter.admission_type_id,
        "discharge_disposition_id": encounter.discharge_disposition_id,
        "admission_source_id": encounter.admission_source_id,
        "time_in_hospital": encounter.time_in_hospital,
        "payer_code": encounter.payer_code or "?",
        "medical_specialty": encounter.medical_specialty or "?",
        "num_lab_procedures": encounter.num_lab_procedures,
        "num_procedures": encounter.num_procedures,
        "num_medications": encounter.num_medications,
        "number_outpatient": encounter.number_outpatient,
        "number_emergency": encounter.number_emergency,
        "number_inpatient": encounter.number_inpatient,
        "diag_1": encounter.diag_1 or "?",
        "diag_2": encounter.diag_2 or "?",
        "diag_3": encounter.diag_3 or "?",
        "number_diagnoses": encounter.number_diagnoses,
        "max_glu_serum": encounter.max_glu_serum,
        "A1Cresult": encounter.A1Cresult,
        "metformin": encounter.metformin,
        "repaglinide": encounter.repaglinide,
        "nateglinide": encounter.nateglinide,
        "chlorpropamide": encounter.chlorpropamide,
        "glimepiride": encounter.glimepiride,
        "acetohexamide": encounter.acetohexamide,
        "glipizide": encounter.glipizide,
        "glyburide": encounter.glyburide,
        "tolbutamide": encounter.tolbutamide,
        "pioglitazone": encounter.pioglitazone,
        "rosiglitazone": encounter.rosiglitazone,
        "acarbose": encounter.acarbose,
        "miglitol": encounter.miglitol,
        "troglitazone": encounter.troglitazone,
        "tolazamide": encounter.tolazamide,
        "examide": encounter.examide,
        "citoglipton": encounter.citoglipton,
        "insulin": encounter.insulin,
        "glyburide-metformin": encounter.glyburide_metformin,
        "glipizide-metformin": encounter.glipizide_metformin,
        "glimepiride-pioglitazone": encounter.glimepiride_pioglitazone,
        "metformin-rosiglitazone": encounter.metformin_rosiglitazone,
        "metformin-pioglitazone": encounter.metformin_pioglitazone,
        "change": encounter.change,
        "diabetesMed": encounter.diabetesMed,
        "readmitted": "NO",  # Placeholder, not used for prediction
    }

    return pd.DataFrame([data])


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict_readmission(encounter: EncounterRequest):
    """
    Predict readmission risk for a single encounter.
    """
    if model is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Please train the model first."
        )

    try:
        # Process encounter
        df = process_encounter(encounter)

        # Clean data (creates missing indicators and handles missing values)
        df_clean = clean_data(df)

        # Apply feature engineering
        df_features = engineer_features(df_clean)

        # Prepare features
        X, _, _ = prepare_features(df_features)

        # Scale features
        X_scaled = scaler.transform(X)

        # Predict
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0, 1]

        # Determine risk level
        if probability < 0.1:
            risk_level = "Low"
        elif probability < 0.25:
            risk_level = "Medium"
        else:
            risk_level = "High"

        return PredictionResponse(
            encounter_id=encounter.encounter_id,
            readmission_risk=float(probability),
            prediction=int(prediction),
            risk_level=risk_level,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict readmission risk for multiple encounters.
    """
    if model is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Please train the model first."
        )

    try:
        results = []
        for encounter in request.encounters:
            # Process encounter
            df = process_encounter(encounter)

            # Clean data (creates missing indicators and handles missing values)
            df_clean = clean_data(df)

            # Apply feature engineering
            df_features = engineer_features(df_clean)

            # Prepare features
            X, _, _ = prepare_features(df_features)

            # Scale features
            X_scaled = scaler.transform(X)

            # Predict
            prediction = model.predict(X_scaled)[0]
            probability = model.predict_proba(X_scaled)[0, 1]

            # Determine risk level
            if probability < 0.1:
                risk_level = "Low"
            elif probability < 0.25:
                risk_level = "Medium"
            else:
                risk_level = "High"

            results.append(
                PredictionResponse(
                    encounter_id=encounter.encounter_id,
                    readmission_risk=float(probability),
                    prediction=int(prediction),
                    risk_level=risk_level,
                )
            )

        return results
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch prediction error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
