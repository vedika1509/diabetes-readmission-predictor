# Diabetes Readmission Prediction Pipeline

A machine learning pipeline to predict 30-day hospital readmissions for diabetic patients, with a production-ready API service.

## Business Context

Managing chronic conditions like diabetes generates large amounts of encounter-level data. This project uses machine learning to identify patients at high risk of readmission within 30 days, enabling healthcare organizations to:

- **Optimize care planning**: Allocate resources to high-risk patients
- **Reduce costs**: Prevent avoidable readmissions through early intervention
- **Improve outcomes**: Provide targeted care management for at-risk patients

## Project Structure

```
.
├── diabetes_features.csv          # Feature metadata/descriptions
├── diabetic_data.csv              # Main dataset (101,766 encounters)
├── IDS_mapping.csv                # ID mappings for admission/discharge codes
├── Exploratory_analysis.ipynb     # EDA and data exploration
├── data_processing.py             # Data cleaning and feature engineering
├── train_model.py                 # Model training script
├── api.py                         # FastAPI service
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## EDA Findings and Assumptions

### Data Structure
- **101,766 encounters** from **~71,518 unique patients**
- **50 features** including demographics, clinical data, medications, and lab results
- **Target variable**: `readmitted` with 3 categories (NO, <30 days, >30 days)

### Key Observations

1. **Class Imbalance**: Only 11.2% of patients are readmitted within 30 days
   - This requires careful handling (class_weight='balanced' in model)

2. **Missing Data**:
   - `max_glu_serum`: 94.7% missing → Created binary indicator for missingness and elevated levels
   - `A1Cresult`: 83.3% missing → Created binary indicator for missingness and elevated levels
   - `weight`: >95% missing → Dropped from model
   - `payer_code` and `medical_specialty`: Many '?' values → Created missing indicators

3. **Data Quality**:
   - '?' used as missing value indicator in multiple columns
   - 'None' used in medication columns to indicate not prescribed
   - Age is binned into 10-year intervals (converted to numeric midpoint)

4. **Feature Engineering**:
   - Created `num_active_medications`: Count of medications with "Steady" or "Up" status
   - Created interaction features: age × medications, time × medications
   - Simplified race categories (Caucasian, AfricanAmerican, Other, Unknown)
   - Binary encoding for gender, diabetes medication, medication changes

### Assumptions

- Multiple encounters per patient are treated independently (no patient-level aggregation)
- '?' and 'None' represent missing/unknown values
- Age intervals converted to numeric midpoints for modeling
- High missing rate features (max_glu_serum, A1Cresult) are informative through missing indicators

## Core Modeling Approach

### Problem Definition

**Predict 30-day readmission risk** for diabetic patients at discharge.

**Business Value**:
- Early identification enables targeted interventions
- Reduces avoidable readmissions and associated costs
- Improves patient outcomes through proactive care management

### Model Selection

**Random Forest Classifier** with the following rationale:
- Handles mixed data types (numeric and categorical) well
- Provides feature importance for interpretability
- Robust to outliers and missing data
- Built-in handling of non-linear relationships

### Model Configuration

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced',  # Addresses class imbalance
    random_state=42
)
```

### Feature Set (25 features)

**Demographics**: age_numeric, gender_binary, race_simplified

**Admission/Discharge**: admission_type_id, discharge_disposition_id, admission_source_id, time_in_hospital

**Clinical**: num_lab_procedures, num_procedures, num_medications, number_diagnoses, number_outpatient, number_emergency, number_inpatient

**Medications**: num_active_medications, medication_change, diabetes_med

**Lab Results**: max_glu_serum_elevated, A1Cresult_elevated, max_glu_serum_missing, A1Cresult_missing

**Missing Indicators**: payer_code_missing, medical_specialty_missing

**Interactions**: age_medications_interaction, time_medications_interaction

### Model Evaluation

The model is evaluated using:
- **Classification Report**: Precision, Recall, F1-score for both classes
- **Confusion Matrix**: True/False positives and negatives
- **ROC-AUC Score**: Overall discriminative ability

**Expected Performance**:
- ROC-AUC: ~0.65-0.70 (moderate discriminative ability)
- Precision for positive class: Lower due to class imbalance
- Recall for positive class: Higher to catch more at-risk patients

### Limitations and Considerations

1. **Class Imbalance**: 11.2% positive rate makes it challenging to achieve high precision
2. **Missing Data**: High missing rates in key clinical features (glucose, A1C)
3. **Temporal Leakage Risk**: Multiple encounters per patient could introduce leakage if not handled carefully
4. **Feature Engineering**: Simplified approach; more sophisticated feature engineering could improve performance
5. **Model Interpretability**: While Random Forest provides feature importance, individual predictions are less interpretable than linear models

**Production Considerations**:
- Model should be retrained periodically as data distribution changes
- Threshold tuning may be needed based on business priorities (precision vs recall)
- Monitoring for data drift and model performance degradation
- Clinical validation required before deployment

## Additional Business Questions

### 1. Medication Adherence and Readmission Risk

**Question**: How does medication adherence (changes, number of active medications) correlate with readmission risk?

**Business Value**: 
- Identify patients who may benefit from medication management programs
- Optimize medication regimens to reduce readmissions
- Cost savings through targeted interventions

**Approach**:
- Analyze medication change patterns and their relationship to readmissions
- Build predictive models using medication history features
- Segment patients by medication adherence patterns

### 2. Resource Utilization Prediction

**Question**: Can we predict length of stay and resource utilization (lab procedures, medications) based on patient characteristics at admission?

**Business Value**:
- Improve capacity planning and resource allocation
- Optimize staffing and inventory management
- Reduce costs through better resource utilization

**Approach**:
- Regression models for continuous outcomes (length of stay, number of procedures)
- Classification models for high vs low resource utilization
- Feature importance analysis to identify key drivers

### 3. Patient Segmentation for Care Management

**Question**: Can we identify distinct patient segments with different readmission risk profiles and care needs?

**Business Value**:
- Develop targeted care pathways for different patient segments
- Optimize care management program enrollment
- Improve patient outcomes through personalized care plans

**Approach**:
- Clustering analysis (K-means, hierarchical clustering) on patient characteristics
- Association rule mining to find patterns in high-risk patients
- Build separate models for each segment if segments show distinct patterns

## How to Run the Service Locally

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Process Data and Train Model

```bash
# Process and clean data
python data_processing.py

# Train the model
python train_model.py
```

This will create:
- `diabetes_data.db`: SQLite database with processed data
- `readmission_model.pkl`: Trained model
- `feature_scaler.pkl`: Feature scaler
- `feature_names.pkl`: Feature names
- `label_encoder_race.pkl`: Label encoder for race

### 3. Start the API Service

```bash
python api.py
```

Or using uvicorn directly:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

### 4. API Documentation

Once the service is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Example Request/Response

### Health Check

**Using curl (Linux/Mac/Git Bash)**:
```bash
curl http://localhost:8000/health
```

**Using PowerShell (Windows)**:
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health" -Method Get
```

**Using Python**:
```python
python test_api.py
```

**Response**:
```json
{
  "status": "ok"
}
```

### Single Prediction

**Using curl (Linux/Mac/Git Bash)**:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "encounter_id": 123456,
    "patient_nbr": 789012,
    "race": "Caucasian",
    "gender": "Male",
    "age": "[60-70)",
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "admission_source_id": 7,
    "time_in_hospital": 5,
    "num_lab_procedures": 45,
    "num_procedures": 2,
    "num_medications": 18,
    "number_diagnoses": 8,
    "number_outpatient": 0,
    "number_emergency": 1,
    "number_inpatient": 0,
    "change": "Ch",
    "diabetesMed": "Yes",
    "insulin": "Steady",
    "metformin": "Steady"
  }'
```

**Using PowerShell (Windows)**:
```powershell
$body = @{
    encounter_id = 123456
    patient_nbr = 789012
    race = "Caucasian"
    gender = "Male"
    age = "[60-70)"
    admission_type_id = 1
    discharge_disposition_id = 1
    admission_source_id = 7
    time_in_hospital = 5
    num_lab_procedures = 45
    num_procedures = 2
    num_medications = 18
    number_diagnoses = 8
    number_outpatient = 0
    number_emergency = 1
    number_inpatient = 0
    change = "Ch"
    diabetesMed = "Yes"
    insulin = "Steady"
    metformin = "Steady"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -Body $body -ContentType "application/json"
```

**Using Python script (Recommended - works on all platforms)**:
```bash
python test_api.py
```

**Response**:
```json
{
  "encounter_id": 123456,
  "readmission_risk": 0.23,
  "prediction": 1,
  "risk_level": "Medium"
}
```

### Batch Prediction

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "encounters": [
      {
        "encounter_id": 123456,
        "patient_nbr": 789012,
        "race": "Caucasian",
        "gender": "Male",
        "age": "[60-70)",
        "admission_type_id": 1,
        "discharge_disposition_id": 1,
        "admission_source_id": 7,
        "time_in_hospital": 5,
        "num_lab_procedures": 45,
        "num_procedures": 2,
        "num_medications": 18,
        "number_diagnoses": 8,
        "change": "Ch",
        "diabetesMed": "Yes"
      }
    ]
  }'
```

## Model Artifacts

After training, the following files are created:
- `readmission_model.pkl`: Trained Random Forest model
- `feature_scaler.pkl`: StandardScaler for feature normalization
- `feature_names.pkl`: List of feature names in correct order
- `label_encoder_race.pkl`: Label encoder for race categories
- `diabetes_data.db`: SQLite database with processed data

## Notes

- The model uses a **balanced class weight** to handle the 11.2% positive class rate
- Risk levels are defined as:
  - **Low**: Probability < 0.1
  - **Medium**: 0.1 ≤ Probability < 0.25
  - **High**: Probability ≥ 0.25
- All optional fields in the API have sensible defaults
- The service includes error handling and validation

## Time Investment

This project was developed within a ~2-3 hour time constraint, focusing on:
- Clear problem definition and business value
- Practical, production-ready implementation
- Comprehensive documentation
- Reproducible pipeline

## Future Improvements

Given more time, potential enhancements include:
- More sophisticated feature engineering (diagnosis code grouping, temporal features)
- Hyperparameter tuning (GridSearchCV, RandomizedSearchCV)
- Model ensemble methods
- Cross-validation for more robust evaluation
- Model interpretability tools (SHAP values)
- Comprehensive unit tests
- Docker containerization
- CI/CD pipeline

