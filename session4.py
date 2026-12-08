# ==============================================================================
# Session 4: FastAPI + Pydantic + RequestValidationError + Postman Collection
# (Questions 1, 2, 3, and 4)
# ==============================================================================
# Setup required before running this file locally:
#   pip install fastapi uvicorn joblib pandas scikit-learn numpy httpx
#
# To run the FastAPI server (after splitting or exporting fastapi_app.py):
#   uvicorn session4:app --reload --port 8000
#   (or create fastapi_app.py from this code and run:
#    uvicorn fastapi_app:app --reload --port 8000)
# ==============================================================================

import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestRegressor

FEATURE_COLUMNS = [
    "age_years",
    "km_driven",
    "engine_cc",
    "owner_count",
    "brand_tier",
]
MODEL_VERSION = "v1"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "bike_price_v1.joblib")


def ensure_trained_model() -> None:
    """Train and save models/bike_price_v1.joblib if not already present."""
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

    rf_model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    rf_model.fit(df[FEATURE_COLUMNS], df["price_inr"])
    joblib.dump(rf_model, MODEL_PATH)


ensure_trained_model()
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Bike Price Prediction API")


# ==============================================================================
# Question 2: Pydantic Model BikeListing
# ==============================================================================
class BikeListing(BaseModel):
    age_years: float = Field(..., ge=0, le=30)
    km_driven: float = Field(..., ge=0)
    engine_cc: float = Field(..., ge=70, le=500)
    owner_count: int = Field(..., ge=1, le=5)
    brand_tier: int = Field(..., ge=1, le=3)


# ==============================================================================
# Question 1: Custom RequestValidationError Handler (422 JSON response)
# ==============================================================================
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    fields = []
    for err in exc.errors():
        loc = err.get("loc", ())
        if loc:
            field_name = str(loc[-1])
            if field_name not in fields:
                fields.append(field_name)

    return JSONResponse(
        status_code=422,
        content={
            "error": "invalid_input",
            "fields": fields,
        },
    )


# ==============================================================================
# Question 2: GET /health and POST /predict
# ==============================================================================
@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict")
def predict(listing: BikeListing):
    row = [[getattr(listing, col) for col in FEATURE_COLUMNS]]
    df = pd.DataFrame(row, columns=FEATURE_COLUMNS)
    predicted_price_inr = int(round(float(model.predict(df)[0])))
    return {
        "predicted_price_inr": predicted_price_inr,
        "model_version": MODEL_VERSION,
    }


# ==============================================================================
# Questions 3 & 4: Generate bike_price_api.postman_collection.json
# ==============================================================================
def build_postman_collection(base_url: str = "http://127.0.0.1:8000") -> dict:
    def _make_item(name: str, method: str, path: str, body: dict | None, tests: list[str]) -> dict:
        item = {
            "name": name,
            "event": [
                {
                    "listen": "test",
                    "script": {
                        "type": "text/javascript",
                        "exec": tests,
                    },
                }
            ],
            "request": {
                "method": method,
                "header": [{"key": "Content-Type", "value": "application/json"}],
                "url": {
                    "raw": f"{base_url}{path}",
                    "protocol": "http",
                    "host": ["127", "0", "0", "1"],
                    "port": "8000",
                    "path": [p for p in path.strip("/").split("/") if p],
                },
            },
        }
        if body is not None:
            item["request"]["body"] = {
                "mode": "raw",
                "raw": json.dumps(body, indent=2),
            }
        return item

    valid_predict_tests = [
        "pm.test('Status code is 200', function () {",
        "    pm.response.to.have.status(200);",
        "});",
        "pm.test('predicted_price_inr is a number above 0', function () {",
        "    const data = pm.response.json();",
        "    pm.expect(data.predicted_price_inr).to.be.a('number');",
        "    pm.expect(data.predicted_price_inr).to.be.above(0);",
        "});",
    ]

    collection = {
        "info": {
            "name": "bike_price_api",
            "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json",
        },
        "item": [
            _make_item(
                "GET Health",
                "GET",
                "/health",
                None,
                [
                    "pm.test('Status code is 200', function () {",
                    "    pm.response.to.have.status(200);",
                    "});",
                ],
            ),
            _make_item(
                "POST Predict - Valid Listing 1",
                "POST",
                "/predict",
                {
                    "age_years": 4,
                    "km_driven": 32000,
                    "engine_cc": 150,
                    "owner_count": 1,
                    "brand_tier": 2,
                },
                valid_predict_tests,
            ),
            _make_item(
                "POST Predict - Valid Listing 2",
                "POST",
                "/predict",
                {
                    "age_years": 2,
                    "km_driven": 12000,
                    "engine_cc": 200,
                    "owner_count": 1,
                    "brand_tier": 3,
                },
                valid_predict_tests,
            ),
            {
                "name": "error_cases",
                "item": [
                    _make_item(
                        "Wrong Path /predicts (404)",
                        "POST",
                        "/predicts",
                        {
                            "age_years": 4,
                            "km_driven": 32000,
                            "engine_cc": 150,
                            "owner_count": 1,
                            "brand_tier": 2,
                        },
                        [
                            "pm.test('Status code is 404', function () {",
                            "    pm.response.to.have.status(404);",
                            "});",
                        ],
                    ),
                    _make_item(
                        "GET to /predict (405)",
                        "GET",
                        "/predict",
                        None,
                        [
                            "pm.test('Status code is 405', function () {",
                            "    pm.response.to.have.status(405);",
                            "});",
                        ],
                    ),
                    _make_item(
                        "Missing engine_cc (422)",
                        "POST",
                        "/predict",
                        {
                            "age_years": 4,
                            "km_driven": 32000,
                            "owner_count": 1,
                            "brand_tier": 2,
                        },
                        [
                            "pm.test('Status code is 422', function () {",
                            "    pm.response.to.have.status(422);",
                            "});",
                            "pm.test('Error equals invalid_input', function () {",
                            "    const data = pm.response.json();",
                            "    pm.expect(data.error).to.eql('invalid_input');",
                            "});",
                        ],
                    ),
                    _make_item(
                        "Non-numeric km_driven (422)",
                        "POST",
                        "/predict",
                        {
                            "age_years": 4,
                            "km_driven": "abc",
                            "engine_cc": 150,
                            "owner_count": 1,
                            "brand_tier": 2,
                        },
                        [
                            "pm.test('Status code is 422', function () {",
                            "    pm.response.to.have.status(422);",
                            "});",
                            "pm.test('Error equals invalid_input', function () {",
                            "    const data = pm.response.json();",
                            "    pm.expect(data.error).to.eql('invalid_input');",
                            "});",
                        ],
                    ),
                ],
            },
        ],
    }
    return collection


def export_postman_collection() -> str:
    out_path = os.path.join(BASE_DIR, "bike_price_api.postman_collection.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(build_postman_collection(), f, indent=2)
    return out_path


# ==============================================================================
# Verification Suite (runs all Session 4 FastAPI + error_cases checks)
# ==============================================================================
def run_all_checks() -> None:
    from fastapi.testclient import TestClient

    client = TestClient(app)

    # 1. GET /health
    r_health = client.get("/health")
    print("GET /health ->", r_health.status_code, r_health.json())
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok", "model_version": "v1"}

    # 2. POST /predict valid listing 1: 4, 32000, 150, 1, 2
    r_p1 = client.post(
        "/predict",
        json={
            "age_years": 4,
            "km_driven": 32000,
            "engine_cc": 150,
            "owner_count": 1,
            "brand_tier": 2,
        },
    )
    print("POST /predict (listing 1) ->", r_p1.status_code, r_p1.json())
    assert r_p1.status_code == 200
    assert r_p1.json()["predicted_price_inr"] > 0

    # 3. POST /predict valid listing 2
    r_p2 = client.post(
        "/predict",
        json={
            "age_years": 2,
            "km_driven": 12000,
            "engine_cc": 200,
            "owner_count": 1,
            "brand_tier": 3,
        },
    )
    print("POST /predict (listing 2) ->", r_p2.status_code, r_p2.json())
    assert r_p2.status_code == 200
    assert r_p2.json()["predicted_price_inr"] > 0

    # 4. error_cases: 404, 405, 422 missing engine_cc, 422 km_driven='abc'
    r_404 = client.post("/predicts", json={})
    print("POST /predicts (404) ->", r_404.status_code, r_404.json())
    assert r_404.status_code == 404

    r_405 = client.get("/predict")
    print("GET /predict (405) ->", r_405.status_code, r_405.json())
    assert r_405.status_code == 405

    r_422_missing = client.post(
        "/predict",
        json={"age_years": 4, "km_driven": 32000, "owner_count": 1, "brand_tier": 2},
    )
    print("POST /predict (missing engine_cc) ->", r_422_missing.status_code, r_422_missing.json())
    assert r_422_missing.status_code == 422
    assert r_422_missing.json()["error"] == "invalid_input"
    assert "engine_cc" in r_422_missing.json()["fields"]

    r_422_type = client.post(
        "/predict",
        json={
            "age_years": 4,
            "km_driven": "abc",
            "engine_cc": 150,
            "owner_count": 1,
            "brand_tier": 2,
        },
    )
    print("POST /predict (km_driven='abc') ->", r_422_type.status_code, r_422_type.json())
    assert r_422_type.status_code == 422
    assert r_422_type.json()["error"] == "invalid_input"
    assert "km_driven" in r_422_type.json()["fields"]

    collection_path = export_postman_collection()
    print("Exported Postman collection to:", collection_path)
    print("ALL SESSION 4 FASTAPI CHECKS PASSED!")


if __name__ == "__main__":
    if "--export-postman" in sys.argv:
        print("Exported:", export_postman_collection())
    else:
        run_all_checks()
