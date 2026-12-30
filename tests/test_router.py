"""Tests for Support Ticket Router."""

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.data import generate_ticket_dataset
from src.train import route_ticket, train_and_evaluate


def test_generate_ticket_dataset():
    df = generate_ticket_dataset(n_samples=100, seed=7)
    assert len(df) == 100
    assert set(df["category"].unique()).issubset(
        {"Billing", "Technical", "Account", "Security", "Feature Request"}
    )


def test_train_and_route_ticket(tmp_path):
    report = train_and_evaluate(artifacts_dir=tmp_path, seed=42)
    assert report["models"]["calibrated_linear_svc"]["macro_f1"] >= 0.90

    res = route_ticket(
        "Charged twice for my Pro subscription invoice #42",
        model_path=tmp_path / "ticket_router.joblib",
    )
    assert res["category"] == "Billing"
    assert res["priority"] == "High"


def test_empty_ticket_raises():
    with pytest.raises(ValueError):
        route_ticket("   ")


def test_fastapi_route_endpoint():
    client = TestClient(app)
    resp = client.post("/route", json={"text": "Need to revoke compromised API key and audit logs."})
    assert resp.status_code == 200
    assert resp.json()["category"] == "Security"
