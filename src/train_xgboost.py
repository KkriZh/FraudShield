import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

DATA_PATH = Path("data/creditcard.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
split_index = int(len(df) * 0.8)
train_df, test_df = df.iloc[:split_index], df.iloc[split_index:]

features = [c for c in df.columns if c not in ("Class", "Time")]
X_train, y_train = train_df[features], train_df["Class"]
X_test, y_test = test_df[features], test_df["Class"]

# Account for the training split's class imbalance.
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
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
model.fit(X_train, y_train)
joblib.dump(
    {"model": model, "features": features},
    MODEL_DIR / "xgboost.joblib",
)
probabilities = model.predict_proba(X_test)[:, 1]
pr_auc = average_precision_score(y_test, probabilities)

precision, recall, thresholds = precision_recall_curve(y_test, probabilities)
valid = precision[:-1] >= 0.90
recall_at_90_precision = float(recall[:-1][valid].max()) if valid.any() else 0.0

results = {
    "xgboost_pr_auc": float(pr_auc),
    "xgboost_recall_at_90_precision": recall_at_90_precision,
    "train_rows": int(len(train_df)),
    "test_rows": int(len(test_df)),
    "test_frauds": int(y_test.sum()),
    "scale_pos_weight": float(scale_pos_weight),
}
(MODEL_DIR / "xgboost_metrics.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8"
)
print(json.dumps(results, indent=2))