"""Synthetic e-commerce SKU pricing & demand dataset generator + ETL."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SKU_CATALOG = [
    {"sku": "SKU-VELA-01", "name": "Vela Aromatica Lavanda 200g", "category": "Casa & Decor", "base_cost": 28.0, "base_price": 79.9, "base_demand": 42.0, "elasticity": -1.65},
    {"sku": "SKU-VELA-02", "name": "Kit Difusor + Home Spray", "category": "Casa & Decor", "base_cost": 46.0, "base_price": 129.9, "base_demand": 28.0, "elasticity": -1.45},
    {"sku": "SKU-MODA-01", "name": "Camiseta Algodao Pima", "category": "Moda", "base_cost": 39.0, "base_price": 119.9, "base_demand": 55.0, "elasticity": -1.85},
    {"sku": "SKU-MODA-02", "name": "Jaqueta Corta-Vento", "category": "Moda", "base_cost": 92.0, "base_price": 249.9, "base_demand": 22.0, "elasticity": -1.55},
    {"sku": "SKU-ELEC-01", "name": "Fone Bluetooth ANC", "category": "Eletronicos", "base_cost": 115.0, "base_price": 289.9, "base_demand": 34.0, "elasticity": -2.10},
    {"sku": "SKU-ELEC-02", "name": "Carregador GaN 65W", "category": "Eletronicos", "base_cost": 54.0, "base_price": 149.9, "base_demand": 48.0, "elasticity": -1.90},
    {"sku": "SKU-BELE-01", "name": "Serum Facial Vitamina C", "category": "Beleza", "base_cost": 31.0, "base_price": 99.9, "base_demand": 60.0, "elasticity": -1.35},
    {"sku": "SKU-ESPO-01", "name": "Garrafa Termica 1L", "category": "Esportes", "base_cost": 36.0, "base_price": 109.9, "base_demand": 38.0, "elasticity": -1.70},
]

FEATURE_COLUMNS = [
    "sku_idx",
    "unit_price",
    "unit_cost",
    "competitor_price",
    "price_ratio_comp",
    "discount_pct",
    "is_weekend",
    "is_promo_campaign",
    "month_sin",
    "month_cos",
    "stock_level",
]


def generate_pricing_history(n_days: int = 365, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate daily SKU-level pricing, competitor, promo, and units_sold history."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end="2026-12-15", periods=n_days, freq="D")

    catalog_df = pd.DataFrame(SKU_CATALOG)
    catalog_df["sku_idx"] = np.arange(len(catalog_df))

    rows: list[dict] = []
    for sku_idx, item in enumerate(SKU_CATALOG):
        base_price = item["base_price"]
        base_cost = item["base_cost"]
        base_demand = item["base_demand"]
        elasticity = item["elasticity"]

        for dt in dates:
            month = dt.month
            is_weekend = int(dt.day_of_week >= 5)
            is_promo = int((dt.day in (11, 12) and month == 11) or rng.random() < 0.14)

            # Price variation (+/- 25%, deeper during promos)
            price_mult = rng.uniform(0.75, 0.92) if is_promo else rng.uniform(0.88, 1.22)
            unit_price = round(max(base_cost * 1.12, base_price * price_mult), 2)

            comp_price = round(base_price * rng.uniform(0.88, 1.15), 2)
            discount_pct = round(max(0.0, (base_price - unit_price) / base_price), 4)
            stock_level = int(rng.integers(15, 220))

            # Log-log demand curve + seasonality + competitor effect + promo lift
            seasonality = 1.0 + 0.18 * np.sin(2 * np.pi * month / 12.0) + 0.12 * is_weekend
            comp_effect = (comp_price / unit_price) ** 0.55
            promo_lift = 1.22 if is_promo else 1.0
            expected_demand = (
                base_demand
                * ((unit_price / base_price) ** elasticity)
                * seasonality
                * comp_effect
                * promo_lift
            )
            units_sold = int(max(0, rng.poisson(lam=max(0.5, expected_demand))))

            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "sku": item["sku"],
                    "sku_idx": sku_idx,
                    "product_name": item["name"],
                    "category": item["category"],
                    "unit_cost": base_cost,
                    "base_price": base_price,
                    "unit_price": unit_price,
                    "competitor_price": comp_price,
                    "price_ratio_comp": round(unit_price / comp_price, 4),
                    "discount_pct": discount_pct,
                    "is_weekend": is_weekend,
                    "is_promo_campaign": is_promo,
                    "month_sin": round(float(np.sin(2 * np.pi * month / 12.0)), 4),
                    "month_cos": round(float(np.cos(2 * np.pi * month / 12.0)), 4),
                    "stock_level": stock_level,
                    "units_sold": units_sold,
                    "revenue": round(units_sold * unit_price, 2),
                    "profit": round(units_sold * (unit_price - base_cost), 2),
                }
            )

    history_df = pd.DataFrame(rows)
    return catalog_df, history_df


def run_etl(output_dir: Path, n_days: int = 365, seed: int = 42) -> Path:
    raw_dir = output_dir / "raw"
    processed_dir = output_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    catalog_df, history_df = generate_pricing_history(n_days=n_days, seed=seed)
    catalog_df.to_csv(raw_dir / "sku_catalog.csv", index=False)
    out_path = processed_dir / "pricing_history.csv"
    history_df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate e-commerce pricing & demand dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--n-days", type=int, default=365)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = run_etl(args.output_dir, n_days=args.n_days, seed=args.seed)
    print(f"Pricing ETL completed: {out}")


if __name__ == "__main__":
    main()
