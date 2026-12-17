"""Deterministic synthetic inventory and sales record generator.

The original iNeuron project worked with real course data. This rebuild
uses fully synthetic records generated below. No real company, store, or
customer data is included.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS = [
    ("SKU-001", "Wireless Mouse", "Technology", 14.0, 29.99),
    ("SKU-002", "Keyboard", "Technology", 28.0, 59.99),
    ("SKU-003", "Monitor", "Technology", 110.0, 219.99),
    ("SKU-004", "Headset", "Technology", 42.0, 89.99),
    ("SKU-005", "Laptop Stand", "Technology", 18.0, 39.99),
    ("SKU-006", "Office Chair", "Furniture", 85.0, 179.99),
    ("SKU-007", "Desk", "Furniture", 150.0, 319.99),
    ("SKU-008", "Bookshelf", "Furniture", 105.0, 229.99),
    ("SKU-009", "Paper Pack", "Office Supplies", 6.0, 14.99),
    ("SKU-010", "Binder", "Office Supplies", 4.0, 9.99),
    ("SKU-011", "Pen Set", "Office Supplies", 3.0, 8.99),
    ("SKU-012", "Storage Box", "Office Supplies", 8.0, 19.99),
    ("SKU-013", "Label Printer", "Office Supplies", 45.0, 99.99),
    ("SKU-014", "Desk Lamp", "Furniture", 22.0, 49.99),
    ("SKU-015", "Webcam", "Technology", 35.0, 79.99),
    ("SKU-016", "USB Hub", "Technology", 12.0, 27.99),
    ("SKU-017", "Notebook", "Office Supplies", 2.5, 6.99),
    ("SKU-018", "Whiteboard", "Furniture", 60.0, 129.99),
    ("SKU-019", "Chair Mat", "Furniture", 20.0, 44.99),
    ("SKU-020", "Cable Kit", "Technology", 7.0, 16.99),
    ("SKU-021", "File Cabinet", "Furniture", 95.0, 199.99),
    ("SKU-022", "Stapler", "Office Supplies", 5.0, 11.99),
    ("SKU-023", "Tablet Stand", "Technology", 16.0, 34.99),
    ("SKU-024", "Desk Organizer", "Office Supplies", 9.0, 21.99),
    ("SKU-025", "Standing Desk", "Furniture", 260.0, 549.99),
]
STORES = ["Store A", "Store B", "Store C", "Store D"]


def generate_records(n_records: int = 20000, seed: int = 42) -> pd.DataFrame:
    """Generate exactly n_records synthetic daily SKU and store records."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01")
    n_days = 400
    # Base daily demand per SKU, higher for low-cost supplies.
    base_demand = {sku: float(rng.uniform(1, 7)) for sku, *_ in PRODUCTS}
    lead_times = {sku: int(rng.integers(3, 15)) for sku, *_ in PRODUCTS}

    combos = [
        (day, sku_index, store_index)
        for day in range(n_days)
        for sku_index in range(len(PRODUCTS))
        for store_index in range(len(STORES))
    ]
    chosen = rng.choice(len(combos), size=n_records, replace=False)
    rows = []
    for combo_index in chosen:
        day, sku_index, store_index = combos[int(combo_index)]
        sku, product, category, unit_cost, unit_price = PRODUCTS[sku_index]
        date = start + pd.Timedelta(days=int(day))
        trend = 1.0 + 0.0006 * day
        weekly = 1.25 if date.weekday() in (4, 5) else 0.9 if date.weekday() == 6 else 1.0
        seasonal = 1.0 + 0.18 * np.sin(2 * np.pi * (date.dayofyear / 365.0))
        store_factor = [1.15, 1.0, 0.85, 0.7][store_index]
        expected = base_demand[sku] * trend * weekly * seasonal * store_factor
        units_sold = int(rng.poisson(max(expected, 0.1)))
        lead_time = lead_times[sku]
        safety_stock = int(np.ceil(1.65 * np.sqrt(max(expected, 1.0)) * np.sqrt(lead_time)))
        reorder_point = int(np.ceil(expected * lead_time + safety_stock))
        inventory = int(max(0, rng.normal(reorder_point * 1.35, max(reorder_point * 0.35, 3))))
        stockout = bool(inventory < units_sold)
        rows.append(
            {
                "record_date": date.date().isoformat(),
                "store": STORES[store_index],
                "sku": sku,
                "product_name": product,
                "category": category,
                "units_sold": units_sold,
                "inventory_on_hand": inventory,
                "reorder_point": reorder_point,
                "safety_stock": safety_stock,
                "lead_time_days": lead_time,
                "unit_cost": unit_cost,
                "unit_price": unit_price,
                "revenue": round(units_sold * unit_price, 2),
                "stockout_flag": int(stockout),
            }
        )
    frame = pd.DataFrame(rows).sort_values(["record_date", "store", "sku"])
    return frame.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/inventory_records.csv")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_records(args.records, args.seed)
    frame.to_csv(output, index=False)
    print(f"Wrote {len(frame)} synthetic records to {output}")


if __name__ == "__main__":
    main()
