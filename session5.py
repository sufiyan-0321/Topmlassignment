# ==============================================================================
# Session 5: Streamlit App, Pinned Requirements, Streamlit Cloud & HF Spaces
# (Questions 1, 2, 3, and 4)
# ==============================================================================

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

FEATURE_COLUMNS = [
    "age_years",
    "km_driven",
    "engine_cc",
    "owner_count",
    "brand_tier",
]
SCIKIT_LEARN_VERSION = "1.9.1"  # Observed from: python3 -m pip show scikit-learn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "bike_price_api")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "bike_price_v1.joblib")


# ==============================================================================
# Question 1: streamlit_app.py (loads model directly with @st.cache_resource)
# ==============================================================================
STREAMLIT_APP_CODE = '''import os
import joblib
import pandas as pd
import streamlit as st

FEATURE_COLUMNS = [
    "age_years",
    "km_driven",
    "engine_cc",
    "owner_count",
    "brand_tier",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "bike_price_v1.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Used Bike Price Predictor")
st.write("Loads models/bike_price_v1.joblib directly (no Flask/FastAPI server call).")

model = load_model()

age_years = st.number_input("Age (years)", min_value=0, max_value=30, value=4, step=1)
km_driven = st.number_input("Kilometers Driven", min_value=0, value=32000, step=500)
engine_cc = st.number_input("Engine CC", min_value=70, max_value=500, value=150, step=10)
owner_count = st.number_input("Owner Count", min_value=1, max_value=5, value=1, step=1)
brand_tier = st.number_input("Brand Tier (1-3)", min_value=1, max_value=3, value=2, step=1)

if st.button("Predict"):
    input_df = pd.DataFrame(
        [[age_years, km_driven, engine_cc, owner_count, brand_tier]],
        columns=FEATURE_COLUMNS,
    )
    predicted_price_inr = int(round(float(model.predict(input_df)[0])))
    st.metric(label="Estimated Bike Price (INR)", value=f"₹{predicted_price_inr:,}")
'''


# ==============================================================================
# Question 2: requirements.txt & .gitignore
# ==============================================================================
REQUIREMENTS_TXT = f"""streamlit
joblib
pandas
scikit-learn=={SCIKIT_LEARN_VERSION}
"""

GITIGNORE_TXT = """deploy_test_env/
__pycache__/
*.pyc
.DS_Store
"""


# ==============================================================================
# Questions 3 & 4: README.md templates (GitHub + Hugging Face Space header)
# ==============================================================================
README_MD = """# Bike Price Prediction App

## Live demo (Streamlit)
<!-- Paste your Streamlit Community Cloud URL here after deploying -->
https://<your-app-name>.streamlit.app

## Live demo (Hugging Face)
<!-- Paste your Hugging Face Space URL here after deploying -->
https://huggingface.co/spaces/<your-username>/bike_price_space
"""

HF_SPACE_README_HEADER = """---
title: Bike Price Space
emoji: 🏍️
colorFrom: blue
colorTo: green
sdk: streamlit
app_file: streamlit_app.py
pinned: false
---
"""


def ensure_trained_model() -> None:
    """Train and save bike_price_api/models/bike_price_v1.joblib if missing."""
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


def build_session5_files_and_verify() -> None:
    ensure_trained_model()

    os.makedirs(PROJECT_DIR, exist_ok=True)
    files_to_write = {
        "streamlit_app.py": STREAMLIT_APP_CODE,
        "requirements.txt": REQUIREMENTS_TXT,
        ".gitignore": GITIGNORE_TXT,
        "README.md": README_MD,
        "HF_SPACE_README_HEADER.md": HF_SPACE_README_HEADER,
    }
    for name, content in files_to_write.items():
        with open(os.path.join(PROJECT_DIR, name), "w", encoding="utf-8") as f:
            f.write(content)

    # Verify direct joblib model predictions (matching API price for 4, 32000, 150, 1, 2)
    loaded_model = joblib.load(MODEL_PATH)
    test_listings = [
        [4, 32000, 150, 1, 2],
        [2, 12000, 200, 1, 3],
        [8, 65000, 125, 2, 1],
    ]
    df_test = pd.DataFrame(test_listings, columns=FEATURE_COLUMNS)
    preds = [int(round(float(p))) for p in loaded_model.predict(df_test)]

    print("Generated Session 5 files inside:", PROJECT_DIR)
    print("Pinned scikit-learn version:", SCIKIT_LEARN_VERSION)
    for row, price in zip(test_listings, preds):
        print(f"Listing {row} -> Estimated Price (INR): ₹{price:,} ({price})")


if __name__ == "__main__":
    build_session5_files_and_verify()

# ==============================================================================
# ACTUAL OBSERVED OUTPUT (python3 session5.py)
# ==============================================================================
# Generated Session 5 files inside: /Users/sufiyan/Desktop/ML Assignment/bike_price_api
# Pinned scikit-learn version: 1.9.1
# Listing [4, 32000, 150, 1, 2] -> Estimated Price (INR): ₹101,343 (101343)
# Listing [2, 12000, 200, 1, 3] -> Estimated Price (INR): ₹161,751 (161751)
# Listing [8, 65000, 125, 2, 1] -> Estimated Price (INR): ₹54,461 (54461)
