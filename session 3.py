# ==============================================================================
# Session 3: Bike Price Flask API (Questions 1, 2, 3, and 4)
# ==============================================================================

import math
import os
import sys
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from sklearn.ensemble import RandomForestRegressor

FEATURE_COLUMNS = [
    "age_years",
    "km_driven",
    "engine_cc",
    "owner_count",
    "brand_tier",
]
MODEL_VERSION = "v1"
MAX_BATCH_SIZE = 100

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "bike_price_v1.joblib")


# ==============================================================================
# Question 3 (Hint): Train & save models/bike_price_v1.joblib if not present
# ==============================================================================
def ensure_trained_model() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    if os.path.exists(MODEL_PATH):
        return

    rng = np.random.default_rng(42)
    n_samples = 1000

    age_years = rng.integers(0, 21, size=n_samples)
    km_driven = rng.integers(500, 120001, size=n_samples)
    engine_cc = rng.choice([100, 110, 125, 150, 160, 200, 250, 350, 500], size=n_samples)
    owner_count = rng.integers(1, 5, size=n_samples)
    brand_tier = rng.integers(1, 4, size=n_samples)

    base_price = (
        30000
        + engine_cc * 480
        + brand_tier * 18000
        - age_years * 4200
        - km_driven * 0.25
        - (owner_count - 1) * 5500
    )
    noise = rng.normal(0, 3500, size=n_samples)
    price_inr = np.clip(np.round(base_price + noise), 12000, None).astype(int)

    df = pd.DataFrame(
        {
            "age_years": age_years,
            "km_driven": km_driven,
            "engine_cc": engine_cc,
            "owner_count": owner_count,
            "brand_tier": brand_tier,
            "price_inr": price_inr,
        }
    )

    X = df[FEATURE_COLUMNS]
    y = df["price_inr"]

    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=8,
        random_state=42,
    )
    rf_model.fit(X, y)
    joblib.dump(rf_model, MODEL_PATH)


ensure_trained_model()

# Load model once at startup
model = joblib.load(MODEL_PATH)
app = Flask(__name__)


def _validate_listing(data):
    """Validate one bike listing payload (used by /predict and /predict_batch)."""
    if not isinstance(data, dict):
        return None, "Each listing must be a JSON object."

    cleaned = {}
    for field in FEATURE_COLUMNS:
        if field not in data or data[field] is None:
            return None, f"Missing required field: '{field}'."

        val = data[field]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            return None, f"Field '{field}' must be a valid finite number."

        cleaned[field] = float(val)

    if cleaned["age_years"] < 0 or cleaned["age_years"] > 30:
        return None, "Field 'age_years' must be between 0 and 30."

    if cleaned["km_driven"] < 0:
        return None, "Field 'km_driven' must not be negative."

    return cleaned, None


def _predict_rows(rows):
    """Build DataFrame in training column order and return rounded INR prices."""
    df = pd.DataFrame(
        [[row[col] for col in FEATURE_COLUMNS] for row in rows],
        columns=FEATURE_COLUMNS,
    )
    preds = model.predict(df)
    return [int(round(float(p))) for p in preds]


# ==============================================================================
# Question 3: GET /health
# ==============================================================================
@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_version": MODEL_VERSION}), 200


# ==============================================================================
# Question 4 & Question 1: POST /predict with input validation
# ==============================================================================
@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if data is None or not isinstance(data, dict):
        return jsonify({"error": "Request body must be valid JSON."}), 400

    cleaned, error_msg = _validate_listing(data)
    if error_msg is not None:
        return jsonify({"error": error_msg}), 400

    predicted_price_inr = _predict_rows([cleaned])[0]
    return jsonify(
        {
            "predicted_price_inr": predicted_price_inr,
            "model_version": MODEL_VERSION,
        }
    ), 200


# ==============================================================================
# Question 2: POST /predict_batch (up to 100 listings)
# ==============================================================================
@app.post("/predict_batch")
def predict_batch():
    data = request.get_json(silent=True)
    if data is None or not isinstance(data, list):
        return jsonify({"error": "Request body must be a valid JSON list."}), 400

    if len(data) == 0:
        return jsonify({"error": "Batch list must not be empty."}), 400

    if len(data) > MAX_BATCH_SIZE:
        return jsonify({"error": f"Batch list must contain at most {MAX_BATCH_SIZE} items."}), 400

    cleaned_rows = []
    for idx, item in enumerate(data):
        cleaned, error_msg = _validate_listing(item)
        if error_msg is not None:
            return jsonify({"error": f"Item at index {idx}: {error_msg}"}), 400
        cleaned_rows.append(cleaned)

    predicted_prices_inr = _predict_rows(cleaned_rows)
    return jsonify(
        {
            "predicted_prices_inr": predicted_prices_inr,
            "model_version": MODEL_VERSION,
        }
    ), 200


# ==============================================================================
# Tests for Questions 1, 2, 3, and 4 (using app.test_client())
# ==============================================================================
def run_all_tests():
    client = app.test_client()
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    # Q3: Test GET /health
    health_resp = client.get("/health")
    health_json = health_resp.get_json()
    log(f"GET /health -> {health_resp.status_code} {health_json}")
    assert health_resp.status_code == 200
    assert health_json == {"status": "ok", "model_version": "v1"}

    # Q4 & Q1: Test valid POST /predict with exact input 4, 32000, 150, 1, 2
    valid_payload = {
        "age_years": 4,
        "km_driven": 32000,
        "engine_cc": 150,
        "owner_count": 1,
        "brand_tier": 2,
    }
    predict_resp = client.post("/predict", json=valid_payload)
    predict_json = predict_resp.get_json()
    log(f"POST /predict (valid) -> {predict_resp.status_code} {predict_json}")
    assert predict_resp.status_code == 200
    assert isinstance(predict_json["predicted_price_inr"], int)
    assert predict_json["model_version"] == "v1"

    # Q1: One test per bad-input case asserting status 400
    resp_missing = client.post(
        "/predict",
        json={"age_years": 4, "km_driven": 32000, "engine_cc": 150, "owner_count": 1},
    )
    log(f"POST /predict (missing field) -> {resp_missing.status_code} {resp_missing.get_json()}")
    assert resp_missing.status_code == 400

    resp_non_num = client.post(
        "/predict",
        json={
            "age_years": 4,
            "km_driven": "thirty-two-thousand",
            "engine_cc": 150,
            "owner_count": 1,
            "brand_tier": 2,
        },
    )
    log(f"POST /predict (non-numeric) -> {resp_non_num.status_code} {resp_non_num.get_json()}")
    assert resp_non_num.status_code == 400

    resp_bad_age = client.post(
        "/predict",
        json={"age_years": 35, "km_driven": 32000, "engine_cc": 150, "owner_count": 1, "brand_tier": 2},
    )
    log(f"POST /predict (age_years > 30) -> {resp_bad_age.status_code} {resp_bad_age.get_json()}")
    assert resp_bad_age.status_code == 400

    resp_neg_km = client.post(
        "/predict",
        json={"age_years": 4, "km_driven": -500, "engine_cc": 150, "owner_count": 1, "brand_tier": 2},
    )
    log(f"POST /predict (negative km_driven) -> {resp_neg_km.status_code} {resp_neg_km.get_json()}")
    assert resp_neg_km.status_code == 400

    resp_not_json = client.post("/predict", data="not valid json", content_type="text/plain")
    log(f"POST /predict (not JSON) -> {resp_not_json.status_code} {resp_not_json.get_json()}")
    assert resp_not_json.status_code == 400

    # Q2: Test POST /predict_batch for 3 listings vs 3 separate /predict calls
    three_listings = [
        valid_payload,
        {"age_years": 2, "km_driven": 12000, "engine_cc": 200, "owner_count": 1, "brand_tier": 3},
        {"age_years": 8, "km_driven": 65000, "engine_cc": 125, "owner_count": 2, "brand_tier": 1},
    ]

    individual_prices = []
    for item in three_listings:
        r = client.post("/predict", json=item)
        assert r.status_code == 200
        individual_prices.append(r.get_json()["predicted_price_inr"])

    batch_resp = client.post("/predict_batch", json=three_listings)
    batch_json = batch_resp.get_json()
    log(f"POST /predict_batch (3 listings) -> {batch_resp.status_code} {batch_json}")
    log(f"Individual /predict prices       -> {individual_prices}")
    assert batch_resp.status_code == 200
    assert batch_json["predicted_prices_inr"] == individual_prices

    # Q2: Empty list and >100 items must return 400
    resp_empty = client.post("/predict_batch", json=[])
    log(f"POST /predict_batch (empty) -> {resp_empty.status_code} {resp_empty.get_json()}")
    assert resp_empty.status_code == 400

    resp_too_many = client.post("/predict_batch", json=[valid_payload] * 101)
    log(f"POST /predict_batch (>100 items) -> {resp_too_many.status_code} {resp_too_many.get_json()}")
    assert resp_too_many.status_code == 400

    log("\nALL SESSION 3 TESTS PASSED!")

    log_path = os.path.join(BASE_DIR, "flask_test_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    if "--serve" in sys.argv:
        app.run(port=5000)
    else:
        run_all_tests()

# ==============================================================================
# ACTUAL OBSERVED OUTPUT (python3 "session 3.py")
# ==============================================================================
# GET /health -> 200 {'model_version': 'v1', 'status': 'ok'}
# POST /predict (valid) -> 200 {'model_version': 'v1', 'predicted_price_inr': 101343}
# POST /predict (missing field) -> 400 {'error': "Missing required field: 'brand_tier'."}
# POST /predict (non-numeric) -> 400 {'error': "Field 'km_driven' must be a valid finite number."}
# POST /predict (age_years > 30) -> 400 {'error': "Field 'age_years' must be between 0 and 30."}
# POST /predict (negative km_driven) -> 400 {'error': "Field 'km_driven' must not be negative."}
# POST /predict (not JSON) -> 400 {'error': 'Request body must be valid JSON.'}
# POST /predict_batch (3 listings) -> 200 {'model_version': 'v1', 'predicted_prices_inr': [101343, 161751, 54461]}
# Individual /predict prices       -> [101343, 161751, 54461]
# POST /predict_batch (empty) -> 400 {'error': 'Batch list must not be empty.'}
# POST /predict_batch (>100 items) -> 400 {'error': 'Batch list must contain at most 100 items.'}
#
# ALL SESSION 3 TESTS PASSED!
