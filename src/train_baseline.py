import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/creditcard.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

# The CSV is already ordered by time. Keep the later 20% completely held out.
split_index = int(len(df) * 0.8)
train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

features = [column for column in df.columns if column not in ("Class", "Time")]
X_train = train_df[features]
y_train = train_df["Class"]
X_test = test_df[features]
y_test = test_df["Class"]

# Fit the scaler on training data only to avoid leakage.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
)
model.fit(X_train_scaled, y_train)
joblib.dump(
    {"model": model, "scaler": scaler, "features": features},
    MODEL_DIR / "baseline.joblib",
)
probabilities = model.predict_proba(X_test_scaled)[:, 1]
pr_auc = average_precision_score(y_test, probabilities)

precision, recall, thresholds = precision_recall_curve(y_test, probabilities)
valid = precision[:-1] >= 0.90
recall_at_90_precision = float(recall[:-1][valid].max()) if valid.any() else 0.0

results = {
    "baseline_pr_auc": float(pr_auc),
    "baseline_recall_at_90_precision": recall_at_90_precision,
    "train_rows": int(len(train_df)),
    "test_rows": int(len(test_df)),
    "test_frauds": int(y_test.sum()),
}
(MODEL_DIR / "baseline_metrics.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8"
)

print(json.dumps(results, indent=2))