# FraudShield

FraudShield is a local credit card transaction risk screening demo. It includes a trained XGBoost classifier, SHAP explanations for individual scores, a responsive web dashboard, and CSV batch scoring.

## Start the app

Python 3.10–3.12 is recommended. From the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn src.app:app --reload
```

Open <http://127.0.0.1:8000>. API documentation is available at <http://127.0.0.1:8000/docs>.

The trained model is stored in `models/xgboost.joblib`. The training dataset is not included in version control because it is large. If the model artifact is missing, place the original dataset at `data/creditcard.csv` and run:

```powershell
python src/train_xgboost.py
```

The app resolves model and static-file paths from its own location, so it can be launched from any working directory.

## Using the dashboard

- **Single transaction:** enter amount and the 28 anonymized `V1`–`V28` features, then choose Analyze. Expand Advanced model inputs to enter the PCA values. The default zeros are only a demonstration input.
- **Batch CSV:** upload up to 5,000 rows with numeric columns named `Amount` and `V1` through `V28`. A `Time` column is accepted but optional and is not used by this trained model. The output shows each probability and whether it crosses the configured threshold.
- **API:** `POST /score` accepts `Time`, `Amount`, and `V1` through `V28`. `POST /score/csv` accepts a multipart CSV file. `GET /health` reports service status.

The model was trained on an anonymized PCA dataset. Amount and the PCA features are predictors; time is required by the single-score API for compatibility with the source transaction schema but is not a predictor in this model. The configured flag threshold is `0.8720065355`. A flagged score is a review signal, not a determination that fraud occurred. SHAP values show model contribution direction and magnitude, not causal explanations.

## Model workflow

- `src/train_xgboost.py` trains and saves the production scoring artifact.
- `src/train_baseline.py` trains the logistic regression comparison.
- `src/evaluate.py` reports held-out chronological evaluation and API latency.
- `src/eda.py` prints basic dataset statistics.
- `tests/test_api.py` contains the API contract tests.

Run tests from the project root with `python -m pytest`.
