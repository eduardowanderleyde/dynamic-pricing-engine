"""FastAPI service for dynamic pricing and demand simulation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data.generate_pricing_data import SKU_CATALOG
from src.models.train_and_optimize import optimize_price_for_context

MODEL_PATH = Path(os.getenv("PRICING_MODEL_PATH", "models/demand_model.joblib"))
METRICS_PATH = Path(os.getenv("PRICING_METRICS_PATH", "models/metrics.json"))

SKU_MAP = {item["sku"]: (idx, item) for idx, item in enumerate(SKU_CATALOG)}

app = FastAPI(
    title="Dynamic Pricing & Elasticity API",
    version="1.0.0",
    description="Estimates SKU demand elasticity and optimizes prices for maximum profit.",
)


class OptimizeRequest(BaseModel):
    sku: str = Field(..., examples=["SKU-VELA-01"])
    competitor_price: float = Field(..., gt=0)
    is_weekend: int = Field(0, ge=0, le=1)
    is_promo_campaign: int = Field(0, ge=0, le=1)
    month: int = Field(12, ge=1, le=12)
    stock_level: int = Field(100, ge=1)
    min_margin_pct: float = Field(0.15, ge=0.05, le=0.7)


def _load_model():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail=f"Model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/skus")
def list_skus() -> list[dict]:
    return SKU_CATALOG


@app.get("/metrics")
def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics file not found")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/optimize")
def optimize(req: OptimizeRequest) -> dict:
    if req.sku not in SKU_MAP:
        raise HTTPException(status_code=404, detail=f"Unknown SKU: {req.sku}")
    sku_idx, item = SKU_MAP[req.sku]
    model = _load_model()
    result = optimize_price_for_context(
        model=model,
        sku_idx=sku_idx,
        unit_cost=item["base_cost"],
        competitor_price=req.competitor_price,
        base_price=item["base_price"],
        is_weekend=req.is_weekend,
        is_promo_campaign=req.is_promo_campaign,
        month=req.month,
        stock_level=req.stock_level,
        min_margin_pct=req.min_margin_pct,
    )
    return {"sku": req.sku, "product_name": item["name"], **result}
