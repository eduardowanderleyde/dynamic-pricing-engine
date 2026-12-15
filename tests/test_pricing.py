"""Tests for dynamic pricing ETL, monotonic training, optimization, and API."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import main as api_main
from src.data.generate_pricing_data import run_etl
from src.models.train_and_optimize import train_demand_model


def test_pricing_pipeline_and_api(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"

    history_path = run_etl(data_dir, n_days=120, seed=7)
    assert history_path.exists()

    summary = train_demand_model(history_path, models_dir, test_size=0.2, random_state=7)
    best = summary["best_model"]
    assert best in summary["candidates"]
    assert summary["candidates"][best]["r2"] > 0.5
    assert len(summary["estimated_elasticities"]) == 8

    monkeypatch.setattr(api_main, "MODEL_PATH", models_dir / "demand_model.joblib")
    monkeypatch.setattr(api_main, "METRICS_PATH", models_dir / "metrics.json")

    client = TestClient(api_main.app)
    assert client.get("/health").status_code == 200
    assert len(client.get("/skus").json()) == 8

    resp = client.post(
        "/optimize",
        json={
            "sku": "SKU-VELA-01",
            "competitor_price": 79.9,
            "is_weekend": 1,
            "is_promo_campaign": 0,
            "month": 12,
            "stock_level": 100,
            "min_margin_pct": 0.2,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["optimal_price"] > 28.0
    assert "explanation" in body and len(body["explanation"]) > 10
    assert len(body["curve"]) == 30

    # Verify monotonic demand: higher price must not predict higher units
    units = [pt["expected_units"] for pt in body["curve"]]
    for prev_u, next_u in zip(units, units[1:]):
        assert next_u <= prev_u + 1e-6
