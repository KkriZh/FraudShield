from pathlib import Path
import shap
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
THRESHOLD = 0.8720065355300903
MODEL_PATH = Path("models/xgboost.joblib")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["features"]
explainer = shap.TreeExplainer(model)
app = FastAPI(title="FraudShield API", version="0.1.0")


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Anonymized PCA features; bounds prevent accidental malformed payloads.
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(ge=0)
    Time: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok", "model": "xgboost"}


@app.post("/score")
def score(transaction: Transaction):
    row = transaction.model_dump()
    X = pd.DataFrame([{name: row[name] for name in features}], columns=features)
    probability = float(model.predict_proba(X)[0, 1])
    shap_values = explainer.shap_values(X)
    values = shap_values[0] if getattr(shap_values, "ndim", 0) == 2 else shap_values
    top_indices = sorted(
        range(len(values)),
        key=lambda index: abs(float(values[index])),
        reverse=True,
    )[:3]

    reasons = [
        {
            "feature": features[index],
            "shap_value": float(values[index]),
            "direction": (
                "increases_fraud_score"
                if values[index] > 0
                else "decreases_fraud_score"
            ),
        }
        for index in top_indices
    ]

    return {
        "fraud_probability": probability,
        "flag": probability >= THRESHOLD,
        "threshold": THRESHOLD,
        "reasons": reasons,
    }