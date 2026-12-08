import joblib
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

model = joblib.load("models/bike_price_v2.joblib")

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if data is None or not isinstance(data, dict):
        return jsonify({"error": "Request body must be valid JSON"}), 400

    required_fields = [
        "age_years",
        "km_driven",
        "engine_cc",
        "owner_count",
        "brand_tier"
    ]

    for field in required_fields:
        if field not in data:
            return jsonify({"error": f"Missing field: {field}"}), 400

    try:
        values = {
            field: float(data[field])
            for field in required_fields
        }
    except (ValueError, TypeError):
        return jsonify({"error": "All fields must be numeric"}), 400

    if not 0 <= values["age_years"] <= 30:
        return jsonify({"error": "age_years must be between 0 and 30"}), 400

    if values["km_driven"] < 0:
        return jsonify({"error": "km_driven cannot be negative"}), 400

    input_data = pd.DataFrame([values], columns=required_fields)

    prediction = model.predict(input_data)[0]

    return jsonify({
        "predicted_price_inr": round(float(prediction), 2)
    }), 200


if __name__ == "__main__":
    app.run(debug=True)
