"""
Data processing and cleaning pipeline for diabetes readmission prediction.
"""

import pickle
import sqlite3

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data():
    """Load all data files."""
    diabetes_features = pd.read_csv("diabetes_features.csv")
    diabetic_data = pd.read_csv("diabetic_data.csv")
    ids_mapping = pd.read_csv("IDS_mapping.csv")
    return diabetes_features, diabetic_data, ids_mapping


def clean_data(df):
    """
    Clean and preprocess the diabetic data.

    Assumptions:
    - '?' represents missing values
    - 'None' in medication columns means not prescribed
    - Weight column mostly missing, will be dropped
    - max_glu_serum and A1Cresult have high missing rates, will be handled
    """
    df = df.copy()

    # Create binary target: readmitted within 30 days
    df["readmitted_30"] = (df["readmitted"] == "<30").astype(int)

    # Handle missing values in weight (mostly '?')
    # Drop weight column as it's >95% missing (if it exists)
    if "weight" in df.columns:
        df = df.drop("weight", axis=1)

    # Handle max_glu_serum and A1Cresult - create binary indicators
    df["max_glu_serum_missing"] = (
        df["max_glu_serum"].isna() | (df["max_glu_serum"] == "None")
    ).astype(int)
    df["A1Cresult_missing"] = (df["A1Cresult"].isna() | (df["A1Cresult"] == "None")).astype(int)

    # For max_glu_serum: encode as binary (normal vs elevated)
    df["max_glu_serum_elevated"] = (
        (df["max_glu_serum"] == ">200") | (df["max_glu_serum"] == ">300")
    ).astype(int)
    df["max_glu_serum_elevated"] = df["max_glu_serum_elevated"].fillna(0)

    # For A1Cresult: encode as binary (normal vs elevated)
    df["A1Cresult_elevated"] = ((df["A1Cresult"] == ">7") | (df["A1Cresult"] == ">8")).astype(int)
    df["A1Cresult_elevated"] = df["A1Cresult_elevated"].fillna(0)

    # Drop original columns
    df = df.drop(["max_glu_serum", "A1Cresult"], axis=1)

    # Handle payer_code and medical_specialty - too many missing/unknown
    # Create binary indicator for missing
    df["payer_code_missing"] = (df["payer_code"] == "?").astype(int)
    df["medical_specialty_missing"] = (df["medical_specialty"] == "?").astype(int)

    # For categorical encoding, we'll keep top categories and group others
    # This will be handled in feature engineering

    # Replace '?' with a consistent missing indicator for other columns
    categorical_cols = df.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        if col not in ["encounter_id", "patient_nbr", "readmitted"]:
            df[col] = df[col].replace("?", "Unknown")

    return df


def engineer_features(df):
    """
    Engineer features for modeling.
    """
    df = df.copy()

    # Age: convert from intervals to numeric (use midpoint)
    age_mapping = {
        "[0-10)": 5,
        "[10-20)": 15,
        "[20-30)": 25,
        "[30-40)": 35,
        "[40-50)": 45,
        "[50-60)": 55,
        "[60-70)": 65,
        "[70-80)": 75,
        "[80-90)": 85,
        "[90-100)": 95,
    }
    df["age_numeric"] = df["age"].map(age_mapping).fillna(65)

    # Medication features: count active medications
    medication_cols = [
        col
        for col in df.columns
        if col
        in [
            "metformin",
            "repaglinide",
            "nateglinide",
            "chlorpropamide",
            "glimepiride",
            "acetohexamide",
            "glipizide",
            "glyburide",
            "tolbutamide",
            "pioglitazone",
            "rosiglitazone",
            "acarbose",
            "miglitol",
            "troglitazone",
            "tolazamide",
            "examide",
            "citoglipton",
            "insulin",
            "glyburide-metformin",
            "glipizide-metformin",
            "glimepiride-pioglitazone",
            "metformin-rosiglitazone",
            "metformin-pioglitazone",
        ]
    ]

    # Count medications that are "Steady" or "Up" (active)
    df["num_active_medications"] = 0
    for col in medication_cols:
        df["num_active_medications"] += ((df[col] == "Steady") | (df[col] == "Up")).astype(int)

    # Change in medications indicator
    df["medication_change"] = (df["change"] == "Ch").astype(int)

    # Diabetes medication indicator
    df["diabetes_med"] = (df["diabetesMed"] == "Yes").astype(int)

    # Simplify race (keep top categories)
    race_mapping = {
        "Caucasian": "Caucasian",
        "AfricanAmerican": "AfricanAmerican",
        "Hispanic": "Other",
        "Asian": "Other",
        "Other": "Other",
        "Unknown": "Unknown",
    }
    df["race_simplified"] = df["race"].map(race_mapping)

    # Simplify gender
    df["gender_binary"] = (df["gender"] == "Male").astype(int)

    # Create interaction features
    df["age_medications_interaction"] = df["age_numeric"] * df["num_medications"]
    df["time_medications_interaction"] = df["time_in_hospital"] * df["num_medications"]

    return df


def prepare_features(df):
    """
    Select and prepare final feature set for modeling.
    """
    # Select features for modeling
    feature_cols = [
        # Demographics
        "age_numeric",
        "gender_binary",
        "race_simplified",
        # Admission/Discharge
        "admission_type_id",
        "discharge_disposition_id",
        "admission_source_id",
        "time_in_hospital",
        # Clinical
        "num_lab_procedures",
        "num_procedures",
        "num_medications",
        "number_diagnoses",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        # Medication features
        "num_active_medications",
        "medication_change",
        "diabetes_med",
        # Lab results
        "max_glu_serum_elevated",
        "A1Cresult_elevated",
        "max_glu_serum_missing",
        "A1Cresult_missing",
        # Missing indicators
        "payer_code_missing",
        "medical_specialty_missing",
        # Interactions
        "age_medications_interaction",
        "time_medications_interaction",
    ]

    # Get categorical columns that need encoding
    categorical_cols = ["race_simplified"]

    # Create feature matrix
    X = df[feature_cols].copy()

    # Encode categorical variables
    le_race = LabelEncoder()
    X["race_simplified"] = le_race.fit_transform(X["race_simplified"].astype(str))

    # Target variable
    y = df["readmitted_30"].values

    return X, y, le_race


def save_to_sqlite(df, db_path="diabetes_data.db"):
    """Save cleaned data to SQLite database."""
    conn = sqlite3.connect(db_path)
    df.to_sql("encounters", conn, if_exists="replace", index=False)
    conn.close()
    print(f"Data saved to {db_path}")


def load_from_sqlite(db_path="diabetes_data.db"):
    """Load data from SQLite database."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM encounters", conn)
    conn.close()
    return df


if __name__ == "__main__":
    # Load and process data
    print("Loading data...")
    _, diabetic_data, _ = load_data()

    print("Cleaning data...")
    df_clean = clean_data(diabetic_data)

    print("Engineering features...")
    df_features = engineer_features(df_clean)

    print("Preparing features...")
    X, y, le_race = prepare_features(df_features)

    # Save processed data
    print("Saving to SQLite...")
    save_to_sqlite(df_features)

    # Save encoders
    with open("label_encoder_race.pkl", "wb") as f:
        pickle.dump(le_race, f)

    print(f"\nFinal feature matrix shape: {X.shape}")
    print(f"Target distribution: {pd.Series(y).value_counts().to_dict()}")
    print("\nData processing complete!")
