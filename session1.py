# 1. <p>Generate 5,000 customers for a fictional mobile operator you name, in a notebook named 'recharge_churn_deploy.ipynb', with monthly_recharge_inr 
# (99, 199, 299, 499, 699 or 999), data_gb_used (0 to 60), calls_minutes (0 to 1,500), tenure_months (1 to 72), complaints_last_3m (0 to 5) and days_since_last_recharge 
# (0 to 90). Set churned to 1 with probability `np.clip(0.05 + 0.006*days_since_last_recharge + 0.05*complaints_last_3m - 0.002*tenure_months, 0.01, 0.95)`. 
# Train `RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)` on a stratified 80/20 split and print accuracy, churn recall and F1.</p>

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score

# Company Name
company_name = "FlashTel"

# Generate 5000 customers
np.random.seed(42)

n = 5000

df = pd.DataFrame({
    'monthly_recharge_inr': np.random.choice([99, 199, 299, 499, 699, 999], n),
    'data_gb_used': np.random.uniform(0, 60, n),
    'calls_minutes': np.random.randint(0, 1501, n),
    'tenure_months': np.random.randint(1, 73, n),
    'complaints_last_3m': np.random.randint(0, 6, n),
    'days_since_last_recharge': np.random.randint(0, 91, n)
})

# Calculate churn probability
probability = np.clip(
    0.05
    + 0.006 * df['days_since_last_recharge']
    + 0.05 * df['complaints_last_3m']
    - 0.002 * df['tenure_months'],
    0.01,
    0.95
)

# Generate churned column
df['churned'] = np.random.binomial(1, probability)

# Features and target
X = df.drop('churned', axis=1)
y = df['churned']

# Stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Company:", company_name)
print("Total Customers:", len(df))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Churn Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))



# 2. <p>Add a function `predict_one(record)` to 'recharge_churn_deploy.ipynb' that takes one customer as a dict, builds a one-row 
# DataFrame in the training column order and returns the churn probability. Time 500 test customers scored one by one in a loop against 
# a single `predict_proba` call on the same 500 rows with `time.perf_counter()`. Print total seconds, milliseconds per customer and the 
# speed-up, and confirm both give the same probabilities with `np.allclose`. Hint: `X_test.iloc[i].to_dict()` gives one record.</p>


import time
import numpy as np
import pandas as pd

# Function to predict one customer
def predict_one(record):

    one_customer = pd.DataFrame(
        [record],
        columns=X_train.columns
    )

    probability = model.predict_proba(one_customer)[0][1]

    return probability


# Select 500 test customers
test_data = X_test.iloc[:500]

# Individual prediction using loop
start_time = time.perf_counter()

individual_predictions = []

for i in range(500):
    record = X_test.iloc[i].to_dict()
    prediction = predict_one(record)
    individual_predictions.append(prediction)

individual_time = time.perf_counter() - start_time


# Batch prediction using single call
start_time = time.perf_counter()

batch_predictions = model.predict_proba(test_data)[:, 1]

batch_time = time.perf_counter() - start_time


# Calculate milliseconds per customer
individual_ms = (individual_time / 500) * 1000
batch_ms = (batch_time / 500) * 1000

# Calculate speed-up
speed_up = individual_time / batch_time if batch_time > 0 else 0

# Compare both predictions
same_predictions = np.allclose(
    individual_predictions,
    batch_predictions
)


# Display results
print("INDIVIDUAL vs BATCH PREDICTION")
print("--------------------------------")

print("Total Customers: 500")

print("\nIndividual Prediction Time:",
      round(individual_time, 4), "seconds")

print("Batch Prediction Time:",
      round(batch_time, 4), "seconds")

print("\nIndividual Milliseconds Per Customer:",
      round(individual_ms, 4), "ms")

print("Batch Milliseconds Per Customer:",
      round(batch_ms, 4), "ms")

print("\nSpeed-up:",
      round(speed_up, 2), "times")

print("Both Predictions Same:", same_predictions)


# 3. <p>Generate 10,000 new customers with customer_id (C00001 to C10000) and the same six feature columns using `np.random.default_rng(7)`, 
# and score them as a nightly retention call list. Save 'churn_batch_scores.csv' with customer_id, churn_probability rounded to 3 decimals and
#  risk_band (High for 0.6 or more, Medium for 0.3 to below 0.6, otherwise Low), then print the customer count per band. Hint: `np.select([p >= 0.6, p >= 0.3], 
# ['High', 'Medium'], default='Low')`. Constraint: Score all rows in one `predict_proba` call, not a loop.</p>


import numpy as np
import pandas as pd

# Generate 10000 new customers
rng = np.random.default_rng(7)

n = 10000

new_customers = pd.DataFrame({
    'customer_id': [f'C{i:05d}' for i in range(1, n + 1)],

    'monthly_recharge_inr': rng.choice(
        [99, 199, 299, 499, 699, 999], n
    ),

    'data_gb_used': rng.uniform(0, 60, n),

    'calls_minutes': rng.integers(0, 1501, n),

    'tenure_months': rng.integers(1, 73, n),

    'complaints_last_3m': rng.integers(0, 6, n),

    'days_since_last_recharge': rng.integers(0, 91, n)
})

# Select six feature columns
X_new = new_customers[X_train.columns]

# Predict all customers in one batch call
p = model.predict_proba(X_new)[:, 1]

# Assign risk bands
risk_band = np.select(
    [p >= 0.6, p >= 0.3],
    ['High', 'Medium'],
    default='Low'
)

# Create final output
batch_scores = pd.DataFrame({
    'customer_id': new_customers['customer_id'],
    'churn_probability': np.round(p, 3),
    'risk_band': risk_band
})

# Save CSV file
batch_scores.to_csv('churn_batch_scores.csv', index=False)

# Print customer count per band
print("Total Customers:", len(batch_scores))

print("\nCustomer Count Per Risk Band:")
print(batch_scores['risk_band'].value_counts())

print("\nFirst 10 Customers:")
print(batch_scores.head(10))

print("\nCSV File Saved Successfully!")


# 4. <p>Write `validate_request(record)` that returns `(True, '')` for a valid customer and `(False, message)` for a missing field, 
# an extra unknown field, a non-number, None, or a value outside the ranges you used when generating data. Make `predict_one` raise `
# ValueError` with that message for bad records, and test 6 bad dicts and 2 good dicts in one cell. Run Restart & Run All, then push 
# the notebook and 'churn_batch_scores.csv' to a GitHub repository named 'recharge_churn_batch'. Hint: `isinstance(True, int)` is True, 
# so reject bool values separately.</p>


# Q4: Request Validation and Error Handling

# Define feature columns
FEATURE_COLUMNS = list(X_train.columns)


# Validation Function
def validate_request(record):

    if not isinstance(record, dict):
        return False, "Record must be a dictionary"

    # Check missing fields
    missing = set(FEATURE_COLUMNS) - set(record.keys())

    if missing:
        return False, f"Missing fields: {sorted(missing)}"

    # Check extra fields
    extra = set(record.keys()) - set(FEATURE_COLUMNS)

    if extra:
        return False, f"Unknown fields: {sorted(extra)}"

    # Check data types and None values
    for key in FEATURE_COLUMNS:

        value = record[key]

        if value is None:
            return False, f"{key} cannot be None"

        if isinstance(value, (bool, np.bool_)):
            return False, f"{key} must be numeric, not boolean"

        if not isinstance(value, (int, float, np.integer, np.floating)):
            return False, f"{key} must be numeric"

        if not np.isfinite(value):
            return False, f"{key} must be finite"

    # Check allowed ranges
    ranges = {
        'monthly_recharge_inr': [99, 199, 299, 499, 699, 999],
        'data_gb_used': (0, 60),
        'calls_minutes': (0, 1500),
        'tenure_months': (1, 72),
        'complaints_last_3m': (0, 5),
        'days_since_last_recharge': (0, 90)
    }

    for key, allowed in ranges.items():

        value = record[key]

        if key == 'monthly_recharge_inr':

            if value not in allowed:
                return False, f"Invalid recharge amount: {value}"

        else:

            if not allowed[0] <= value <= allowed[1]:
                return False, f"{key} is outside allowed range"

    return True, ''


# Updated predict_one function
def predict_one(record):

    valid, message = validate_request(record)

    if not valid:
        raise ValueError(message)

    one_customer = pd.DataFrame(
        [record],
        columns=FEATURE_COLUMNS
    )

    probability = model.predict_proba(one_customer)[0][1]

    return probability


# Create two valid customer records
good_record_1 = X_test.iloc[0].to_dict()
good_record_2 = X_test.iloc[1].to_dict()


# Create six invalid customer records

# 1. Missing field
bad_record_1 = good_record_1.copy()
del bad_record_1['monthly_recharge_inr']

# 2. Extra unknown field
bad_record_2 = good_record_1.copy()
bad_record_2['unknown_field'] = 100

# 3. Non-numeric value
bad_record_3 = good_record_1.copy()
bad_record_3['data_gb_used'] = "invalid"

# 4. None value
bad_record_4 = good_record_1.copy()
bad_record_4['calls_minutes'] = None

# 5. Out-of-range value
bad_record_5 = good_record_1.copy()
bad_record_5['tenure_months'] = 100

# 6. Boolean value
bad_record_6 = good_record_1.copy()
bad_record_6['complaints_last_3m'] = True


# Test six bad records
print("TESTING 6 BAD RECORDS")
print("----------------------")

bad_records = [
    bad_record_1,
    bad_record_2,
    bad_record_3,
    bad_record_4,
    bad_record_5,
    bad_record_6
]

for i, record in enumerate(bad_records, 1):

    try:
        predict_one(record)

    except ValueError as e:
        print(f"Bad Record {i}: Rejected - {e}")


# Test two good records
print("\nTESTING 2 GOOD RECORDS")
print("----------------------")

good_records = [
    good_record_1,
    good_record_2
]

for i, record in enumerate(good_records, 1):

    valid, message = validate_request(record)

    if valid:
        probability = predict_one(record)
        print(f"Good Record {i}: Accepted")
        print("Churn Probability:", round(probability, 4))
    else:
        print(f"Good Record {i}: Rejected - {message}")
