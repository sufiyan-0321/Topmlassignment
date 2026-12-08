#2. <p>Save the trained model as 'bike_model.pkl' with `pickle.dump` and as 'bike_model.joblib' with `joblib.dump`. Load both files back, confirm they 
# give identical predictions on the test set with `np.array_equal`, and write 'serialization_compare.csv' holding file size in KB and load time in milliseconds 
# for each format. Hint: Open pickle files in 'wb' and 'rb' modes, and use `os.path.getsize` for the size in bytes.</p>


import pickle
import joblib
import os
import time
import numpy as np
import pandas as pd

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# 1. Create sample dataset
X, y = make_regression(
    n_samples=500,
    n_features=5,
    noise=10,
    random_state=42
)

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train model
bike_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

bike_model.fit(X_train, y_train)

print("Model Trained Successfully!")

# 4. Save model using Pickle
with open('bike_model.pkl', 'wb') as file:
    pickle.dump(bike_model, file)

print("Pickle Model Saved Successfully!")

# 5. Save model using Joblib
joblib.dump(bike_model, 'bike_model.joblib')

print("Joblib Model Saved Successfully!")

# 6. Load Pickle model and measure time
start_time = time.perf_counter()

with open('bike_model.pkl', 'rb') as file:
    pickle_model = pickle.load(file)

pickle_load_time = (time.perf_counter() - start_time) * 1000

# 7. Load Joblib model and measure time
start_time = time.perf_counter()

joblib_model = joblib.load('bike_model.joblib')

joblib_load_time = (time.perf_counter() - start_time) * 1000

# 8. Compare predictions
pickle_predictions = pickle_model.predict(X_test)
joblib_predictions = joblib_model.predict(X_test)

print(
    "Predictions Identical:",
    np.array_equal(pickle_predictions, joblib_predictions)
)

# 9. Calculate file sizes in KB
pickle_size = os.path.getsize('bike_model.pkl') / 1024
joblib_size = os.path.getsize('bike_model.joblib') / 1024

# 10. Create comparison DataFrame
comparison = pd.DataFrame({
    'Format': ['Pickle', 'Joblib'],
    'File_Size_KB': [pickle_size, joblib_size],
    'Load_Time_MS': [pickle_load_time, joblib_load_time]
})

# 11. Save CSV file
comparison.to_csv('serialization_compare.csv', index=False)

print("\nSerialization Comparison:")
print(comparison)

print("\nCSV File Saved Successfully!")


#2. <p>Train a second model version with `n_estimators=200` and `max_depth=12` on the same split, then save both versions as 'models/bike_price_v1.joblib' and 
# 'models/bike_price_v2.joblib'. Create 'models/model_registry.json' with `json.dump`, holding one entry per version with file name, parameters, test MAE, number 
# of training rows and the date saved. Constraint: v1 must use the same parameters as your first model, and both versions must be tested on the same test rows.</p>



import os
import json
import joblib
import pandas as pd
import numpy as np

from datetime import datetime
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Create sample dataset
X, y = make_regression(
    n_samples=500,
    n_features=5,
    noise=10,
    random_state=42
)

# 2. Split dataset only once
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 3. Create models folder
os.makedirs('models', exist_ok=True)

# 4. Train Model Version 1
model_v1 = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model_v1.fit(X_train, y_train)

pred_v1 = model_v1.predict(X_test)
mae_v1 = mean_absolute_error(y_test, pred_v1)

# Save Version 1
joblib.dump(model_v1, 'models/bike_price_v1.joblib')

# 5. Train Model Version 2
model_v2 = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    random_state=42
)

model_v2.fit(X_train, y_train)

pred_v2 = model_v2.predict(X_test)
mae_v2 = mean_absolute_error(y_test, pred_v2)

# Save Version 2
joblib.dump(model_v2, 'models/bike_price_v2.joblib')

# 6. Create Model Registry
date_saved = datetime.now().strftime('%Y-%m-%d')

model_registry = {
    "v1": {
        "file_name": "bike_price_v1.joblib",
        "parameters": {
            "n_estimators": 100,
            "random_state": 42
        },
        "test_mae": mae_v1,
        "training_rows": len(X_train),
        "date_saved": date_saved
    },

    "v2": {
        "file_name": "bike_price_v2.joblib",
        "parameters": {
            "n_estimators": 200,
            "max_depth": 12,
            "random_state": 42
        },
        "test_mae": mae_v2,
        "training_rows": len(X_train),
        "date_saved": date_saved
    }
}

# 7. Save registry JSON
with open('models/model_registry.json', 'w') as file:
    json.dump(model_registry, file, indent=4)

# 8. Display results
print("Model Version 1 Saved Successfully!")
print("Model Version 2 Saved Successfully!")

print("\nModel Comparison:")
print("Version 1 MAE:", mae_v1)
print("Version 2 MAE:", mae_v2)

print("\nTraining Rows:", len(X_train))
print("Test Rows:", len(X_test))

print("\nModel Registry Created Successfully!")
print("All files saved inside models folder.")


#3. <p>Create a new notebook named 'bike_load_check.ipynb' that never calls `fit()`. Read 'models/model_registry.json', load the version with the lowest test MAE, 
# rebuild the same test set from 'bike_listings.csv' with `random_state=42`, and confirm the recomputed MAE matches the registry within 0.01. Predict prices for 3 
# listings you choose, then push both notebooks, the 'models' folder and the CSV files to a GitHub repository named 'bike_price_api'. Hint: Drop price_inr and keep the training column order before `train_test_split`.</p>



import json
import joblib
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# 1. Generate Bike Dataset
np.random.seed(42)
n = 500

df = pd.DataFrame({
    "brand": np.random.choice(
        ["Honda", "Bajaj", "TVS", "Yamaha", "Royal Enfield"], n
    ),
    "year": np.random.randint(2010, 2026, n),
    "km_driven": np.random.randint(1000, 100000, n),
    "owner": np.random.randint(1, 4, n),
    "engine_cc": np.random.choice([100, 125, 150, 160, 200, 350], n)
})

df["price_inr"] = (
    df["year"] * 500
    - df["km_driven"] * 0.5
    + df["engine_cc"] * 30
    - df["owner"] * 5000
    + np.random.randint(1000, 10000, n)
).clip(lower=5000)

df.to_csv("bike_listings.csv", index=False)
print("Bike dataset created successfully!")

# 2. Prepare Dataset
X = df.drop("price_inr", axis=1)
y = df["price_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train Two Model Versions
preprocessor = ColumnTransformer([
    ("brand", OneHotEncoder(handle_unknown="ignore"), ["brand"])
], remainder="passthrough")

def create_model(n_estimators, max_depth=None):
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        ))
    ])

model_v1 = create_model(100)
model_v2 = create_model(200, 12)

model_v1.fit(X_train, y_train)
model_v2.fit(X_train, y_train)

mae_v1 = mean_absolute_error(y_test, model_v1.predict(X_test))
mae_v2 = mean_absolute_error(y_test, model_v2.predict(X_test))

# 4. Save Models
os.makedirs("models", exist_ok=True)

joblib.dump(model_v1, "models/bike_price_v1.joblib")
joblib.dump(model_v2, "models/bike_price_v2.joblib")

# 5. Create Model Registry
registry = {
    "v1": {
        "file_name": "bike_price_v1.joblib",
        "parameters": {"n_estimators": 100, "max_depth": None},
        "test_mae": float(mae_v1),
        "training_rows": len(X_train),
        "date_saved": pd.Timestamp.now().isoformat()
    },
    "v2": {
        "file_name": "bike_price_v2.joblib",
        "parameters": {"n_estimators": 200, "max_depth": 12},
        "test_mae": float(mae_v2),
        "training_rows": len(X_train),
        "date_saved": pd.Timestamp.now().isoformat()
    }
}

with open("models/model_registry.json", "w") as file:
    json.dump(registry, file, indent=4)

print("Both models trained and registry saved!")

# 6. Load Best Model
with open("models/model_registry.json", "r") as file:
    registry = json.load(file)

best_version = min(registry, key=lambda x: registry[x]["test_mae"])
best_info = registry[best_version]

loaded_model = joblib.load(
    os.path.join("models", best_info["file_name"])
)

print("Best Model:", best_version)

# 7. Rebuild Same Test Set and Verify MAE
predictions = loaded_model.predict(X_test)
recomputed_mae = mean_absolute_error(y_test, predictions)

print("Registered MAE:", best_info["test_mae"])
print("Recomputed MAE:", recomputed_mae)

if abs(recomputed_mae - best_info["test_mae"]) <= 0.01:
    print("MAE Verification Successful!")
else:
    print("MAE Verification Failed!")

# 8. Predict Prices for 3 Bikes
three_bikes = X_test.iloc[:3]
predicted_prices = loaded_model.predict(three_bikes)

result = three_bikes.copy()
result["predicted_price_inr"] = predicted_prices

print("\nPredicted Bike Prices:")
print(result)

result.to_csv("bike_price_predictions.csv", index=False)

print("\nAll tasks completed successfully!")


#4. <p>Generate 2,000 used two-wheeler listings for a fictional Ahmedabad dealer in a notebook named 'bike_price_model.ipynb', 
# with age_years (0 to 15), km_driven, engine_cc (100, 110, 125, 150, 160, 200 or 350), owner_count (1 to 3), brand_tier (1 to 3) 
# and price_inr, so price falls as age and km rise. Save them as 'bike_listings.csv', then train `RandomForestRegressor(n_estimators=100, 
# max_depth=8, random_state=42)` on an 80/20 split with `random_state=42` and print test MAE and RMSE. Hint: Set km_driven as age_years 
# times a random 4,000 to 9,000, and keep prices positive with `np.clip`.</p>



import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Generate 2,000 Used Two-Wheeler Listings
np.random.seed(42)

n = 2000

age_years = np.random.randint(0, 16, n)

km_driven = age_years * np.random.randint(4000, 9001, n)

engine_cc = np.random.choice(
    [100, 110, 125, 150, 160, 200, 350], n
)

owner_count = np.random.randint(1, 4, n)

brand_tier = np.random.randint(1, 4, n)

noise = np.random.randint(-10000, 10001, n)

# 2. Calculate Bike Prices
price_inr = np.clip(
    150000
    + brand_tier * 35000
    + engine_cc * 250
    - age_years * 8500
    - km_driven * 0.8
    - owner_count * 10000
    + noise,
    15000,
    500000
)

# 3. Create DataFrame
df = pd.DataFrame({
    "age_years": age_years,
    "km_driven": km_driven,
    "engine_cc": engine_cc,
    "owner_count": owner_count,
    "brand_tier": brand_tier,
    "price_inr": price_inr.astype(int)
})

print("Dataset Generated Successfully!")
print("Total Listings:", len(df))

# 4. Save Dataset as CSV
df.to_csv("bike_listings.csv", index=False)

print("bike_listings.csv Saved Successfully!")

# 5. Display First 5 Rows
print("\nFirst 5 Listings:")
print(df.head())

# 6. Separate Features and Target
X = df.drop("price_inr", axis=1)
y = df["price_inr"]

# 7. Split Dataset into 80% Training and 20% Testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Rows:", len(X_train))
print("Testing Rows:", len(X_test))

# 8. Train Random Forest Model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

print("\nRandom Forest Model Trained Successfully!")

# 9. Make Predictions
y_pred = model.predict(X_test)

# 10. Calculate MAE and RMSE
mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nModel Evaluation Results:")
print("Test MAE:", round(mae, 2))
print("Test RMSE:", round(rmse, 2))
