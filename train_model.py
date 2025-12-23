"""
Train and evaluate machine learning model for readmission prediction.
"""

import pickle

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_processing import clean_data, engineer_features, load_data, prepare_features


def train_readmission_model():
    """
    Train a model to predict 30-day readmission.

    Business Value:
    - Early identification of high-risk patients
    - Resource allocation and care planning
    - Cost reduction through preventive interventions
    """
    print("=" * 80)
    print("TRAINING READMISSION PREDICTION MODEL")
    print("=" * 80)

    # Load and process data
    print("\n1. Loading and processing data...")
    _, diabetic_data, _ = load_data()
    df_clean = clean_data(diabetic_data)
    df_features = engineer_features(df_clean)
    X, y, le_race = prepare_features(df_features)

    # Split data
    print("\n2. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {X_train.shape[0]:,} samples")
    print(f"Test set: {X_test.shape[0]:,} samples")
    print(f"Positive class rate (train): {y_train.mean():.3f}")
    print(f"Positive class rate (test): {y_test.mean():.3f}")

    # Scale features (optional for Random Forest, but good practice)
    print("\n3. Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    print("\n4. Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",  # Handle class imbalance
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train_scaled, y_train)

    # Evaluate
    print("\n5. Evaluating model...")
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    print("\nClassification Report:")
    print(
        classification_report(y_test, y_pred, target_names=["No Readmission", "Readmission <30d"])
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC-AUC Score: {auc_score:.4f}")

    # Feature importance
    print("\n6. Top 15 Most Important Features:")
    feature_importance = pd.DataFrame(
        {"feature": X_train.columns, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    print(feature_importance.head(15))

    # Save model and scaler
    print("\n7. Saving model artifacts...")
    joblib.dump(model, "readmission_model.pkl")
    joblib.dump(scaler, "feature_scaler.pkl")

    # Save feature names
    with open("feature_names.pkl", "wb") as f:
        pickle.dump(list(X_train.columns), f)

    print("\nModel training complete!")
    print("Model saved as 'readmission_model.pkl'")
    print("Scaler saved as 'feature_scaler.pkl'")

    return model, scaler, X_train.columns


if __name__ == "__main__":
    model, scaler, feature_names = train_readmission_model()
