
from pathlib import Path
import json
import urllib.request
import urllib.error

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "test_fd001_labeled.csv"

BASE_URL = "http://127.0.0.1:8000"
ENGINE_ID = 1

RAW_COLUMNS = (
    ["cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def api_request(method, endpoint, payload=None):

    data = None

    headers = {}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        BASE_URL + endpoint,
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        print(f"HTTP {error.code}:")
        print(error.read().decode("utf-8"))
        raise


def main():

    print("=" * 65)
    print("AEROGUARD - INCREMENTAL ENGINE MONITORING TEST")
    print("=" * 65)

    # Load actual NASA engine history
    df = pd.read_csv(DATA_FILE)

    engine = (
        df[df["engine_id"] == ENGINE_ID]
        .sort_values("cycle")
        .copy()
    )

    readings = engine[RAW_COLUMNS].copy()
    readings["cycle"] = readings["cycle"].astype(int)

    if len(readings) < 21:
        raise ValueError("Need at least 21 readings for this test.")

    # Use first 20 readings to register the engine
    initial_readings = readings.iloc[:20].to_dict(
        orient="records"
    )

    print("\n[1/4] Registering engine...")

    status, start_result = api_request(
        "POST",
        "/monitor/start",
        {
            "engine_id": ENGINE_ID,
            "readings": initial_readings,
        },
    )

    print("HTTP status:", status)
    print("Initial prediction:", start_result["predicted_rul_cycles"])
    print("Initial cycle:", start_result["latest_cycle"])

    assert status == 200
    assert start_result["latest_cycle"] == 20
    assert start_result["feature_count"] == 172

    # Send the actual 21st sensor reading
    new_reading = readings.iloc[20].to_dict()

    print("\n[2/4] Sending new sensor reading...")

    status, update_result = api_request(
        "POST",
        f"/monitor/{ENGINE_ID}/update",
        {"reading": new_reading},
    )

    print("HTTP status:", status)
    print("Updated prediction:", update_result["predicted_rul_cycles"])
    print("Updated cycle:", update_result["latest_cycle"])
    print("Risk category:", update_result["risk_category"])

    assert status == 200
    assert update_result["latest_cycle"] == 21
    assert update_result["history_length"] == 21

    # Retrieve engine monitoring status
    print("\n[3/4] Retrieving monitoring status...")

    status, monitor_result = api_request(
        "GET",
        f"/monitor/{ENGINE_ID}",
    )

    print("HTTP status:", status)
    print("Total readings:", monitor_result["total_readings"])
    print(
        "Prediction history entries:",
        len(monitor_result["prediction_history"]),
    )

    assert status == 200
    assert monitor_result["total_readings"] == 21
    assert len(monitor_result["prediction_history"]) == 2

    # Reset test engine
    print("\n[4/4] Resetting monitoring test...")

    status, reset_result = api_request(
        "DELETE",
        f"/monitor/{ENGINE_ID}/reset",
    )

    print("HTTP status:", status)
    print(reset_result["message"])

    assert status == 200

    print("\n" + "=" * 65)
    print("INCREMENTAL MONITORING TEST: PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
