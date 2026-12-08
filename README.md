# Kinetix FinServe NBFC — Loan Risk App

## Live Demo (Streamlit Community Cloud)
https://<your-app-name>.streamlit.app

## Live Test Results (3 Applications)
| Monthly Income (INR) | Loan Amount (INR) | Tenure (Months) | Credit Score | Existing EMI (INR) | Default Probability | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 120,000 | 200,000 | 36 | 780 | 5,000 | 0.024 | Approve |
| 45,000 | 250,000 | 24 | 610 | 6,000 | 0.397 | Review |
| 22,000 | 400,000 | 12 | 450 | 9,000 | 0.940 | Reject |

## Project Steps (Training to Deployment)
1. Generated 4,000 synthetic loan applications (`loan_risk_training.ipynb`) using `np.random.default_rng(42)` and trained `RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42)` on a stratified 80/20 split, saving `loan_model.joblib`.
2. Built `scoring.py` (`score_application(data)`) and `api.py` (FastAPI `POST /score` validated with Pydantic) and tested via `uvicorn api:app --port 8000` + Postman.
3. Built `app.py` (Streamlit form supporting both `API_URL` via `requests.post` and direct `score_application` fallback).
4. Pushed `scoring.py`, `app.py`, `api.py`, `loan_model.joblib`, and `requirements.txt` (excluding `fastapi` and `uvicorn`) to the public `loan_risk_app` GitHub repo and deployed `app.py` on Streamlit Community Cloud.
