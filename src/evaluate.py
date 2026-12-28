import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from src.app import app
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

df = pd.read_csv(DATA_PATH)
features = [c for c in df.columns if c not in ("Class", "Time")]

n = len(df)
train_end = int(n * 0.64)
validation_end = int(n * 0.80)

train = df.iloc[:train_end]
validation = df.iloc[train_end:validation_end]
test = df.iloc[validation_end:]

X_train, y_train = train[features], train["Class"]
X_val, y_val = validation[features], validation["Class"]
X_test, y_test = test[features], test["Class"]


def choose_threshold(y_true, probabilities, minimum_precision=0.90):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    eligible = precision[:-1] >= minimum_precision

    if not eligible.any():
        return 1.0

    eligible_indices = eligible.nonzero()[0]
    best_index = eligible_indices[recall[:-1][eligible].argmax()]
    return float(thresholds[best_index])


def report(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, probabilities)
    eligible = precision_curve[:-1] >= 0.90
    recall_at_90_precision = (
        float(recall_curve[:-1][eligible].max()) if eligible.any() else 0.0
    )

    true_positives = int(((predictions == 1) & (y_true.to_numpy() == 1)).sum())

    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "recall_at_90_precision": recall_at_90_precision,
        "precision_at_validation_threshold": float(
            true_positives / max(int(predictions.sum()), 1)
        ),
        "recall_at_validation_threshold": float(
            true_positives / max(int(y_true.sum()), 1)
        ),
        "threshold_selected_on_validation": threshold,
        "confusion_matrix_labels": ["actual_non_fraud", "actual_fraud"],
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist(),
    }

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

baseline = LogisticRegression(
    class_weight="balanced", max_iter=1000, random_state=42
)
baseline.fit(X_train_scaled, y_train)
baseline_val_prob = baseline.predict_proba(X_val_scaled)[:, 1]
baseline_test_prob = baseline.predict_proba(X_test_scaled)[:, 1]
baseline_threshold = choose_threshold(y_val, baseline_val_prob)

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
)
xgb.fit(X_train, y_train)
xgb_val_prob = xgb.predict_proba(X_val)[:, 1]
xgb_test_prob = xgb.predict_proba(X_test)[:, 1]
xgb_threshold = choose_threshold(y_val, xgb_val_prob)

results = {
    "split": {
        "train": f"first 64% ({len(train)} rows)",
        "validation": f"next 16% ({len(validation)} rows)",
        "test": f"last 20% ({len(test)} rows)",
        "reason": "Chronological split simulates scoring future transactions.",
    },
    "test_frauds": int(y_test.sum()),
    "baseline": report(y_test, baseline_test_prob, baseline_threshold),
    "xgboost": report(y_test, xgb_test_prob, xgb_threshold),
    "threshold_selection": (
        "Highest-recall threshold meeting at least 90% precision on validation data."
    ),
}
client = TestClient(app)

sample = {
    "Time": 1000.0,
    "Amount": 25.5,
    **{f"V{i}": 0.0 for i in range(1, 29)},
}

latencies_ms = []

for _ in range(1000):
    start = time.perf_counter()
    response = client.post("/score", json=sample)
    latencies_ms.append((time.perf_counter() - start) * 1000)
    response.raise_for_status()

latencies_ms.sort()

results["score_endpoint_latency_ms"] = {
    "requests": len(latencies_ms),
    "p50": latencies_ms[499],
    "p95": latencies_ms[949],
    "measurement": "FastAPI TestClient in-process; excludes network and cold-start latency.",
}
PROJECT_ROOT.joinpath("metrics.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8"
)
print(json.dumps(results, indent=2))