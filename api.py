from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from scoring import score_application

app = FastAPI(title="Kinetix FinServe NBFC Loan Risk API")


class LoanApplication(BaseModel):
    monthly_income_inr: float = Field(..., ge=15000, le=150000)
    loan_amount_inr: float = Field(..., ge=50000, le=500000)
    tenure_months: Literal[12, 24, 36, 48, 60]
    credit_score: int = Field(..., ge=300, le=900)
    existing_emi_inr: float = Field(..., ge=0, le=30000)


@app.post("/score")
def score(application: LoanApplication):
    return score_application(application.model_dump())
