import os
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
