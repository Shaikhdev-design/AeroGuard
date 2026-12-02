
from pathlib import Path
import json

import pandas as pd
import requests


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURES_PATH = ROOT / "models" / "model_features.json"
DATA_PATH = ROOT / "data" / "processed" / "test_fd001_features.csv"

API_URL = "http://127.0.0.1:8000/predict"


# --------------------------------------------------
# LOAD MODEL FEATURE LIST
# --------------------------------------------------

with open(FEATURES_PATH, "r") as file:
    feature_names = json.load(file)

print("=" * 60)
print("AEROGUARD - API INTEGRATION TEST")
print("=" * 60)

print(f"\nExpected model features: {len(feature_names)}")


# --------------------------------------------------
# LOAD A REAL ENGINE RECORD
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print(f"Processed dataset shape: {df.shape}")

missing = [name for name in feature_names if name not in df.columns]

if missing:
    raise ValueError(f"Dataset is missing features: {missing}")

# Select the latest observed record for one test engine.
engine_id = df["engine_id"].iloc[0]
engine_data = df[df["engine_id"] == engine_id].sort_values("cycle")

record = engine_data.iloc[-1]

features = {
    name: float(record[name])
    for name in feature_names
}

print(f"\nSelected engine: {engine_id}")
print(f"Selected cycle: {record['cycle']}")
print(f"Features prepared: {len(features)}")


# --------------------------------------------------
# SEND PREDICTION REQUEST
# --------------------------------------------------

payload = {
    "features": features
}

print("\nSending request to AeroGuard API...")

try:
    response = requests.post(
        API_URL,
        json=payload,
        timeout=30
    )

    print(f"HTTP status: {response.status_code}")

    response.raise_for_status()

    result = response.json()

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)

    print(f"Engine ID: {engine_id}")
    print(f"Cycle: {record['cycle']}")
    print(f"Predicted RUL: {result['predicted_rul_cycles']} cycles")
    print(f"Risk category: {result['risk_category']}")

    print("\nAPI response:")
    print(json.dumps(result, indent=4))

    print("\nAPI INTEGRATION TEST: PASSED")

except requests.exceptions.RequestException as error:
    print("\nAPI REQUEST FAILED")
    print(error)

    if getattr(error, "response", None) is not None:
        print(error.response.text)
