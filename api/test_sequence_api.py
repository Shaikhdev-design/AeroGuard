
from pathlib import Path
import json
import urllib.request
import urllib.error

import joblib
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.feature_engineering import engineer_engine_features

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

RAW_COLUMNS = (
    ["cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

ENGINE_ID = 1
API_URL = "http://127.0.0.1:8000/predict-sequence"


def main():
    print("=" * 65)
    print("AEROGUARD - SEQUENCE API INTEGRATION TEST")
    print("=" * 65)

    # 1. Load actual NASA engine readings
    raw_data = pd.read_csv(
        PROCESSED / "test_fd001_labeled.csv"
    )

    engine_data = (
        raw_data[raw_data["engine_id"] == ENGINE_ID]
        .sort_values("cycle")
        .copy()
    )

    if engine_data.empty:
        raise ValueError("Engine not found.")

    readings_df = engine_data[RAW_COLUMNS].copy()

    cycles = readings_df["cycle"].astype(int).tolist()

    if len(cycles) < 20:
        raise ValueError("At least 20 readings are required.")

    if cycles != list(range(1, len(cycles) + 1)):
        raise ValueError("Engine cycles must be consecutive from cycle 1.")

    readings_df["cycle"] = readings_df["cycle"].astype(int)

    print(f"\nEngine ID: {ENGINE_ID}")
    print(f"Readings: {len(readings_df)}")
    print(f"Cycle range: {cycles[0]} to {cycles[-1]}")

    # 2. Prepare API request
    payload = {
        "engine_id": ENGINE_ID,
        "readings": readings_df.to_dict(orient="records"),
    }

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    print("\n[1/3] Sending sequence to API...")

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            status = response.status
            result = json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as error:
        print("API error:", error.code)
        print(error.read().decode("utf-8"))
        raise

    print("HTTP status:", status)
    print(json.dumps(result, indent=4))

    assert status == 200
    assert result["engine_id"] == ENGINE_ID
    assert result["latest_cycle"] == cycles[-1]
    assert result["history_length"] == len(readings_df)
    assert result["feature_count"] == 172

    # 3. Verify feature engineering against saved dataset
    print("\n[2/3] Verifying 172 generated features...")

    with open(ROOT / "models" / "model_features.json") as file:
        model_features = json.load(file)

    engineered = engineer_engine_features(
        engine_data[["engine_id"] + RAW_COLUMNS].copy()
    )

    generated = (
        engineered.iloc[[-1]][model_features]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
        .to_numpy(dtype=float)
    )

    saved = pd.read_csv(
        PROCESSED / "test_fd001_features.csv"
    )

    reference = saved[
        (saved["engine_id"] == ENGINE_ID)
        & (saved["cycle"] == cycles[-1])
    ]

    if len(reference) != 1:
        raise AssertionError("Reference feature row not found.")

    reference_values = reference[model_features].to_numpy(dtype=float)

    max_difference = np.max(
        np.abs(generated - reference_values)
    )

    print("Feature count:", generated.shape[1])
    print("Maximum feature difference:", max_difference)

    np.testing.assert_allclose(
        generated,
        reference_values,
        rtol=1e-9,
        atol=1e-9,
    )

    print("PASS: Feature calculations match.")

    # 4. Compare API prediction with direct model prediction
    print("\n[3/3] Verifying prediction consistency...")

    model = joblib.load(
        ROOT / "models" / "aeroguard_best_model.joblib"
    )

    local_prediction = float(
        model.predict(
            pd.DataFrame(generated, columns=model_features)
        )[0]
    )

    expected_prediction = round(max(0.0, local_prediction), 2)

    print("Local model prediction:", expected_prediction)
    print("API prediction:", result["predicted_rul_cycles"])

    assert (
        abs(expected_prediction - result["predicted_rul_cycles"])
        <= 0.011
    )

    print("\n" + "=" * 65)
    print("SEQUENCE API INTEGRATION TEST: PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
