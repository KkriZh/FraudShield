import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MODEL_DIR = PROJECT_ROOT / "models"


def load_data():
    return pd.read_csv(DATA_PATH)


def split_data(df):
    features = [column for column in df.columns if column not in ("Class", "Time")]
    X = df[features]
    y = df["Class"]

    # The CSV is already ordered by time, so shuffle=False keeps later rows
    # as the held-out test set.
    return train_test_split(
        X,
        y,
        test_size=0.20,
        shuffle=False,
    )


def train_model(X_train, y_train):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)

    return model, scaler


def evaluate_model(model, scaler, X_train, X_test, y_test):
    X_test_scaled = scaler.transform(X_test)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    pr_auc = average_precision_score(y_test, probabilities)
    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    valid = precision[:-1] >= 0.90
    recall_at_90_precision = (
        float(recall[:-1][valid].max()) if valid.any() else 0.0
    )

    return {
        "baseline_pr_auc": float(pr_auc),
        "baseline_recall_at_90_precision": recall_at_90_precision,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_frauds": int(y_test.sum()),
    }


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    model, scaler = train_model(X_train, y_train)
    results = evaluate_model(model, scaler, X_train, X_test, y_test)

    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "baseline_metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()