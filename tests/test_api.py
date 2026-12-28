from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)

VALID_TRANSACTION = {
    "Time": 1000,
    "Amount": 25.5,
    **{f"V{i}": 0.0 for i in range(1, 29)},
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_score_returns_probability_and_flag():
    response = client.post("/score", json=VALID_TRANSACTION)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["flag"], bool)
    assert len(body["reasons"]) == 3
    assert all(
        reason["direction"] in ("increases_fraud_score", "decreases_fraud_score")
        for reason in body["reasons"]
    )


def test_score_rejects_missing_feature():
    transaction = VALID_TRANSACTION.copy()
    transaction.pop("V1")
    response = client.post("/score", json=transaction)
    assert response.status_code == 422


def test_score_rejects_negative_amount():
    transaction = VALID_TRANSACTION | {"Amount": -1}
    response = client.post("/score", json=transaction)
    assert response.status_code == 422


def test_score_rejects_extra_field():
    transaction = VALID_TRANSACTION | {"Class": 0}
    response = client.post("/score", json=transaction)
    assert response.status_code == 422