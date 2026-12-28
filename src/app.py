from pathlib import Path

import joblib
import pandas as pd
import shap
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost.joblib"
THRESHOLD = 0.8720065355300903

if not MODEL_PATH.exists():
    raise RuntimeError(f"Trained model not found: {MODEL_PATH}. Run src/train_xgboost.py first.")

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["features"]
explainer = shap.TreeExplainer(model)
app = FastAPI(title="FraudShield", version="1.0.0", description="Credit-card transaction risk scoring")
app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "static"), name="static")


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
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


def score_row(row: dict) -> dict:
    X = pd.DataFrame([{name: row[name] for name in features}], columns=features)
    probability = float(model.predict_proba(X)[0, 1])
    raw_values = explainer.shap_values(X)
    values = raw_values[0] if getattr(raw_values, "ndim", 0) == 2 else raw_values
    top_indices = sorted(range(len(values)), key=lambda index: abs(float(values[index])), reverse=True)[:3]
    reasons = [
        {
            "feature": features[index],
            "shap_value": float(values[index]),
            "direction": "increases_fraud_score" if values[index] > 0 else "decreases_fraud_score",
        }
        for index in top_indices
    ]
    return {"fraud_probability": probability, "flag": probability >= THRESHOLD, "threshold": THRESHOLD, "reasons": reasons}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(PROJECT_ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": "xgboost", "version": "1.0.0"}


@app.get("/api/summary")
def summary():
    metrics_path = PROJECT_ROOT / "metrics.json"
    metrics = {}
    if metrics_path.exists():
        import json
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {"threshold": THRESHOLD, "feature_count": len(features), "metrics": metrics}


@app.post("/score")
def score(transaction: Transaction):
    return score_row(transaction.model_dump())


@app.post("/score/csv")
async def score_csv(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=400, detail="Upload a CSV file.")
    try:
        frame = pd.read_csv(file.file)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read this CSV file.") from exc
    required_columns = ["Amount", *features]
    missing = list(dict.fromkeys(name for name in required_columns if name not in frame.columns))
    if missing:
        raise HTTPException(status_code=422, detail={"message": "CSV is missing required model columns.", "missing": missing})
    if frame.empty:
        raise HTTPException(status_code=422, detail="The CSV has no transaction rows.")
    if len(frame) > 5000:
        raise HTTPException(status_code=413, detail="Upload up to 5,000 transactions at a time.")
    try:
        X = frame[features].apply(pd.to_numeric, errors="raise")
        if X.isna().any().any() or X.isin([float("inf"), float("-inf")]).any().any():
            raise ValueError("Missing feature values")
        probabilities = model.predict_proba(X)[:, 1]
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail="CSV model columns must contain numeric values with no blanks.") from exc
    results = []
    for index, probability in enumerate(probabilities):
        results.append({"row": index + 1, "fraud_probability": float(probability), "flag": bool(probability >= THRESHOLD)})
    return {"total": len(results), "flagged": sum(item["flag"] for item in results), "threshold": THRESHOLD, "results": results}
