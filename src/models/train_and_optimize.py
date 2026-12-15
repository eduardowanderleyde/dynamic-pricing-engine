"""Train demand model with monotonic price constraints, estimate elasticity, and optimize prices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.generate_pricing_data import FEATURE_COLUMNS

# Monotonic constraints aligned with FEATURE_COLUMNS:
# unit_price (-1), price_ratio_comp (-1), competitor_price (+1), others unconstrained (0)
MONOTONIC_CONSTRAINTS = [
    0,   # sku_idx
    -1,  # unit_price: higher price must not increase demand
    0,   # unit_cost
    1,   # competitor_price: higher competitor price increases our demand
    -1,  # price_ratio_comp
    1,   # discount_pct: higher discount increases demand
    0,   # is_weekend
    0,   # is_promo_campaign
    0,   # month_sin
    0,   # month_cos
    0,   # stock_level
]


def estimate_sku_elasticities(df: pd.DataFrame) -> dict[str, float]:
    """Estimate log-log price elasticity per SKU from historical observations."""
    elasticities: dict[str, float] = {}
    for sku, grp in df.groupby("sku"):
        valid = grp[grp["units_sold"] > 0]
        if len(valid) < 10:
            elasticities[str(sku)] = -1.5
            continue
        x = np.log(valid["unit_price"].to_numpy(dtype=float))
        y = np.log(valid["units_sold"].to_numpy(dtype=float))
        slope, _ = np.polyfit(x, y, 1)
        elasticities[str(sku)] = round(float(np.clip(slope, -4.0, -0.2)), 3)
    return elasticities


def train_demand_model(
    history_path: Path,
    models_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Benchmark regressors and persist the best model (preferring monotonic HGB)."""
    df = pd.read_csv(history_path)
    X = df[FEATURE_COLUMNS]
    y = df["units_sold"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    candidates = {
        "ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "random_forest": RandomForestRegressor(
            n_estimators=180, max_depth=10, min_samples_leaf=4, random_state=random_state, n_jobs=-1
        ),
        "hist_gradient_boosting_monotonic": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=15,
            monotonic_cst=MONOTONIC_CONSTRAINTS,
            categorical_features=[0],
            random_state=random_state,
        ),
    }

    results: dict[str, dict] = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 0.0, None)
        results[name] = {
            "r2": round(float(r2_score(y_test, preds)), 4),
            "mae": round(float(mean_absolute_error(y_test, preds)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
        }

    # Prefer monotonic HGB for economically consistent pricing curves unless it severely underperforms
    hgb_r2 = results["hist_gradient_boosting_monotonic"]["r2"]
    best_by_r2 = max(results, key=lambda k: results[k]["r2"])
    selected_name = (
        "hist_gradient_boosting_monotonic"
        if hgb_r2 >= results[best_by_r2]["r2"] - 0.03
        else best_by_r2
    )
    selected_model = candidates[selected_name]

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, models_dir / "demand_model.joblib")

    elasticities = estimate_sku_elasticities(df)
    summary = {
        "best_model": selected_name,
        "feature_columns": FEATURE_COLUMNS,
        "n_rows": int(len(df)),
        "candidates": results,
        "estimated_elasticities": elasticities,
    }
    (models_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def explain_pricing_decision(
    elasticity: float,
    baseline_price: float,
    optimal_price: float,
    competitor_price: float,
    profit_lift_pct: float,
    is_weekend: int,
    is_promo_campaign: int,
) -> str:
    """Generate a concise business explanation for the recommended price."""
    reasons: list[str] = []
    if elasticity <= -1.8:
        reasons.append(f"produto muito sensível a preço (elasticidade {elasticity:.2f}), favorecendo ganho no volume")
    elif elasticity <= -1.2:
        reasons.append(f"elasticidade moderada ({elasticity:.2f}), equilibrando margem e giro")
    else:
        reasons.append(f"demanda pouco elástica ({elasticity:.2f}), permitindo sustentar margem maior")

    if competitor_price > baseline_price * 1.05:
        reasons.append("concorrente está mais caro, abrindo espaço para margem maior")
    elif competitor_price < baseline_price * 0.95:
        reasons.append("concorrente está mais barato, pressionando o preço para baixo")

    if is_weekend:
        reasons.append("fim de semana eleva a demanda esperada")
    if is_promo_campaign:
        reasons.append("campanha promocional ativa amplia a conversão")

    direction = "reduzir" if optimal_price < baseline_price else "ajustar"
    return (
        f"Recomenda-se {direction} de R$ {baseline_price:.2f} para R$ {optimal_price:.2f} "
        f"(impacto estimado de {profit_lift_pct:+.1f}% no lucro diário), porque: "
        + "; ".join(reasons)
        + "."
    )


def optimize_price_for_context(
    model,
    sku_idx: int,
    unit_cost: float,
    competitor_price: float,
    base_price: float,
    is_weekend: int = 0,
    is_promo_campaign: int = 0,
    month: int = 12,
    stock_level: int = 100,
    min_margin_pct: float = 0.15,
    max_price_mult: float = 1.35,
    elasticity: float = -1.6,
) -> dict:
    """Find optimal unit price maximizing expected daily profit under margin bounds."""
    min_price = max(unit_cost / max(0.05, 1.0 - min_margin_pct), base_price * 0.65)
    max_price = max(min_price + 1.0, base_price * max_price_mult)

    month_sin = float(np.sin(2 * np.pi * month / 12.0))
    month_cos = float(np.cos(2 * np.pi * month / 12.0))

    def _predict_units(price: float) -> float:
        row = pd.DataFrame(
            [
                {
                    "sku_idx": sku_idx,
                    "unit_price": price,
                    "unit_cost": unit_cost,
                    "competitor_price": competitor_price,
                    "price_ratio_comp": price / max(1.0, competitor_price),
                    "discount_pct": max(0.0, (base_price - price) / max(1.0, base_price)),
                    "is_weekend": is_weekend,
                    "is_promo_campaign": is_promo_campaign,
                    "month_sin": month_sin,
                    "month_cos": month_cos,
                    "stock_level": stock_level,
                }
            ]
        )[FEATURE_COLUMNS]
        return float(max(0.0, model.predict(row)[0]))

    def _neg_profit(price: float) -> float:
        units = _predict_units(price)
        return -(price - unit_cost) * units

    grid = np.linspace(min_price, max_price, 30)
    raw_units = np.array([_predict_units(float(p)) for p in grid], dtype=float)
    # Smooth step-artifacts from tree leaves while preserving monotonic non-increasing demand
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
    padded = np.pad(raw_units, 2, mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    smoothed = np.minimum.accumulate(smoothed)

    curve = []
    best_idx = 0
    best_profit = -1e18
    for idx, (p, u) in enumerate(zip(grid, smoothed)):
        pf = round(float(p), 2)
        uf = round(float(u), 2)
        rev = round(pf * uf, 2)
        prof = round((pf - unit_cost) * uf, 2)
        curve.append(
            {
                "price": pf,
                "expected_units": uf,
                "expected_revenue": rev,
                "expected_profit": prof,
            }
        )
        if prof > best_profit:
            best_profit = prof
            best_idx = idx

    opt_price = curve[best_idx]["price"]
    opt_units = curve[best_idx]["expected_units"]
    opt_revenue = curve[best_idx]["expected_revenue"]
    opt_profit = curve[best_idx]["expected_profit"]
    opt_margin_pct = round(((opt_price - unit_cost) / max(0.01, opt_price)) * 100.0, 1)

    base_units = round(_predict_units(base_price), 2)
    base_revenue = round(base_price * base_units, 2)
    base_profit = round((base_price - unit_cost) * base_units, 2)
    base_margin_pct = round(((base_price - unit_cost) / max(0.01, base_price)) * 100.0, 1)
    profit_lift_pct = round(((opt_profit - base_profit) / max(1.0, abs(base_profit))) * 100.0, 2)

    explanation = explain_pricing_decision(
        elasticity=elasticity,
        baseline_price=base_price,
        optimal_price=opt_price,
        competitor_price=competitor_price,
        profit_lift_pct=profit_lift_pct,
        is_weekend=is_weekend,
        is_promo_campaign=is_promo_campaign,
    )

    return {
        "optimal_price": opt_price,
        "expected_units": opt_units,
        "expected_revenue": opt_revenue,
        "expected_profit": opt_profit,
        "optimal_margin_pct": opt_margin_pct,
        "baseline_price": round(base_price, 2),
        "baseline_units": base_units,
        "baseline_revenue": base_revenue,
        "baseline_profit": base_profit,
        "baseline_margin_pct": base_margin_pct,
        "profit_lift_pct": profit_lift_pct,
        "explanation": explanation,
        "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train demand forecasting model.")
    parser.add_argument("--history-path", type=Path, default=Path("data/processed/pricing_history.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    summary = train_demand_model(args.history_path, args.models_dir)
    print(f"Best demand model: {summary['best_model']} (R2={summary['candidates'][summary['best_model']]['r2']})")


if __name__ == "__main__":
    main()
