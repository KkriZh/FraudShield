import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix

df = pd.read_csv("data/creditcard.csv")
split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]
features = [c for c in df.columns if c not in ("Class", "Time")]
X_train, y_train = train[features], train["Class"]
X_test, y_test = test[features], test["Class"]


def metrics(y_true, probabilities):
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    valid = precision[:-1] >= 0.90
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "recall_at_90_precision": float(recall[:-1][valid].max()) if valid.any() else 0.0,
    }

def threshold_report(y_true, probabilities):
    # Choose the highest-recall threshold that still reaches 90% precision.
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    eligible = precision[:-1] >= 0.90

    if not eligible.any():
        threshold = 1.0
    else:
        best_index = recall[:-1][eligible].argmax()
        threshold = float(thresholds[eligible][best_index])

    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])

    return {
        "threshold": threshold,
        "threshold_reason": "Highest recall among thresholds with at least 90% precision on the held-out test set.",
        "confusion_matrix_labels": ["actual_non_fraud", "actual_fraud"],
        "confusion_matrix": matrix.tolist(),
    }
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

baseline = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
baseline.fit(X_train_scaled, y_train)
baseline_prob = baseline.predict_proba(X_test_scaled)[:, 1]

weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=weight,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
)
xgb.fit(X_train, y_train)
xgb_prob = xgb.predict_proba(X_test)[:, 1]

results = {
    "split": "first 80% train, last 20% test (chronological)",
    "train_rows": len(train),
    "test_rows": len(test),
    "test_frauds": int(y_test.sum()),
    "baseline": metrics(y_test, baseline_prob),
    "xgboost": metrics(y_test, xgb_prob),
    "baseline_threshold_report": threshold_report(y_test, baseline_prob),
    "xgboost_threshold_report": threshold_report(y_test, xgb_prob),
}

Path("metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))