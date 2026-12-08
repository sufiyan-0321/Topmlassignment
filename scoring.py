import os
import joblib
import pandas as pd

FEATURE_COLUMNS = [
    "monthly_income_inr",
    "loan_amount_inr",
    "tenure_months",
    "credit_score",
    "existing_emi_inr",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "loan_model.joblib")

# Load model once at import/startup
_model = joblib.load(MODEL_PATH)


def score_application(data: dict) -> dict:
    """Return default_probability (3 decimals) and Approve/Review/Reject decision."""
    row = [[data[col] for col in FEATURE_COLUMNS]]
    df = pd.DataFrame(row, columns=FEATURE_COLUMNS)
    prob = round(float(_model.predict_proba(df)[0][1]), 3)

    if prob < 0.30:
        decision = "Approve"
    elif prob < 0.60:
        decision = "Review"
    else:
        decision = "Reject"

    return {
        "default_probability": prob,
        "decision": decision,
    }
