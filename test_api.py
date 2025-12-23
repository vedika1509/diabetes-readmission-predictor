"""
Simple test script to demonstrate API usage.
"""

import json

import requests

BASE_URL = "http://localhost:8000"


def test_health():
    """Test health endpoint."""
    print("Testing /health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()


def test_predict():
    """Test prediction endpoint."""
    print("Testing /predict endpoint...")

    # Example encounter data
    encounter_data = {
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
        "metformin": "Steady",
    }

    response = requests.post(f"{BASE_URL}/predict", json=encounter_data)

    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Response: {json.dumps(result, indent=2)}")
        print("\nInterpretation:")
        print(f"  Encounter ID: {result['encounter_id']}")
        print(f"  Readmission Risk: {result['readmission_risk']:.1%}")
        print(f"  Prediction: {'Readmission' if result['prediction'] == 1 else 'No Readmission'}")
        print(f"  Risk Level: {result['risk_level']}")
    else:
        print(f"Error: {response.text}")
    print()


if __name__ == "__main__":
    print("=" * 80)
    print("API TEST SCRIPT")
    print("=" * 80)
    print()

    try:
        test_health()
        test_predict()
        print("Tests completed!")
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to API. Make sure the service is running:")
        print("  python api.py")
    except Exception as e:
        print(f"Error: {e}")
