"""ETL, validation, demand forecasting, and reorder recommendations.

Forecast model: ridge regression implemented with numpy, using a time trend
and day-of-week indicators to predict total daily units sold. It is compared
against a 7-day moving average baseline on a held-out final 60 days.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_data import generate_records

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = {
    "record_date", "store", "sku", "units_sold", "inventory_on_hand",
    "reorder_point", "lead_time_days", "unit_cost", "unit_price", "revenue",
}


def validate_records(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    stats = {"input_rows": int(len(frame))}
    work = frame.copy()
    work["record_date"] = pd.to_datetime(work["record_date"], errors="coerce")
    numeric = ["units_sold", "inventory_on_hand", "reorder_point",
               "lead_time_days", "unit_cost", "unit_price", "revenue"]
    for column in numeric:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.dropna(subset=["record_date"] + numeric)
    stats["rows_after_type_validation"] = int(len(work))
    work = work[(work["units_sold"] >= 0) & (work["inventory_on_hand"] >= 0)
                & (work["lead_time_days"] > 0) & (work["unit_cost"] >= 0)]
    stats["rows_after_range_validation"] = int(len(work))
    work = work.drop_duplicates(subset=["record_date", "store", "sku"])
    stats["rows_after_deduplication"] = int(len(work))
    work["record_date"] = work["record_date"].dt.date.astype(str)
    return work.reset_index(drop=True), stats


def design_matrix(daily: pd.DataFrame, positions: np.ndarray) -> np.ndarray:
    """One-step-ahead features: trend, weekday, lag 1, lag 7, prior 7-day mean.

    Lag features use only demand observed before the day being predicted,
    so there is no leakage from the target day itself.
    """
    parsed = pd.to_datetime(daily["record_date"])
    values = daily["daily_units"].to_numpy(float)
    rows = []
    for pos in positions:
        weekday = parsed.iloc[pos].weekday()
        one_hot = [1.0 if weekday == day else 0.0 for day in range(6)]
        rows.append(
            [1.0, pos / 100.0, *one_hot, values[pos - 1], values[pos - 7],
             values[pos - 7:pos].mean()]
        )
    return np.array(rows)


def fit_ridge(features: np.ndarray, target: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    penalty = alpha * np.eye(features.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(features.T @ features + penalty, features.T @ target)


def forecast_daily_demand(daily: pd.DataFrame, test_days: int = 60) -> tuple[dict, pd.DataFrame]:
    train = daily.iloc[:-test_days].reset_index(drop=True)
    test = daily.iloc[-test_days:].reset_index(drop=True)
    train_positions = np.arange(7, len(train))
    weights = fit_ridge(
        design_matrix(daily, train_positions),
        daily["daily_units"].to_numpy(float)[train_positions],
    )
    test_positions = np.arange(len(train), len(daily))
    model_pred = design_matrix(daily, test_positions) @ weights
    model_pred = np.clip(model_pred, 0, None)
    # One-step 7-day moving average baseline using actual recent demand.
    history = daily["daily_units"].to_numpy(float)
    baseline_pred = np.array(
        [history[len(train) + i - 7: len(train) + i].mean() for i in range(test_days)]
    )
    actual = test["daily_units"].to_numpy(float)

    def metrics(predicted: np.ndarray) -> dict:
        errors = actual - predicted
        return {
            "mae": round(float(np.mean(np.abs(errors))), 2),
            "rmse": round(float(np.sqrt(np.mean(errors ** 2))), 2),
            "mape_pct": round(float(np.mean(np.abs(errors / np.maximum(actual, 1))) * 100), 2),
        }

    result = {
        "target": "total units sold per day across all SKUs and stores, one-step-ahead",
        "train_days": int(len(train)),
        "test_days": int(test_days),
        "ridge_regression": metrics(model_pred),
        "moving_average_7d_baseline": metrics(baseline_pred),
        "mean_daily_units_test_period": round(float(actual.mean()), 2),
    }
    forecast_frame = pd.DataFrame(
        {
            "record_date": test["record_date"],
            "actual_units": actual,
            "ridge_forecast": np.round(model_pred, 2),
            "moving_average_forecast": np.round(baseline_pred, 2),
        }
    )
    return result, forecast_frame


def reorder_recommendations(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["record_date"] = pd.to_datetime(work["record_date"])
    recent_start = work["record_date"].max() - pd.Timedelta(days=89)
    recent = work[work["record_date"] >= recent_start]
    latest = work.sort_values("record_date").groupby(["store", "sku"]).tail(1)
    demand = (
        recent.groupby(["store", "sku"])["units_sold"]
        .agg(avg_daily_demand="mean", demand_std="std")
        .reset_index()
    )
    merged = latest.merge(demand, on=["store", "sku"], how="left")
    merged["demand_std"] = merged["demand_std"].fillna(0)
    merged["safety_stock_calc"] = (
        1.65 * merged["demand_std"] * np.sqrt(merged["lead_time_days"])
    )
    merged["reorder_point_calc"] = (
        merged["avg_daily_demand"] * merged["lead_time_days"]
        + merged["safety_stock_calc"]
    )
    merged["target_stock"] = merged["reorder_point_calc"] + (
        merged["avg_daily_demand"] * 7
    )
    merged["recommended_order_qty"] = np.maximum(
        0, np.ceil(merged["target_stock"] - merged["inventory_on_hand"])
    ).astype(int)
    merged["estimated_order_cost"] = (
        merged["recommended_order_qty"] * merged["unit_cost"]
    ).round(2)
    columns = [
        "store", "sku", "product_name", "category", "inventory_on_hand",
        "avg_daily_demand", "lead_time_days", "reorder_point_calc",
        "recommended_order_qty", "unit_cost", "estimated_order_cost",
    ]
    result = merged[columns].copy()
    result["avg_daily_demand"] = result["avg_daily_demand"].round(2)
    result["reorder_point_calc"] = result["reorder_point_calc"].round(1)
    return result.sort_values("estimated_order_cost", ascending=False).reset_index(drop=True)


def main() -> None:
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "outputs").mkdir(exist_ok=True)
    raw = generate_records(n_records=20000, seed=42)
    raw.to_csv(ROOT / "data" / "inventory_records.csv", index=False)
    clean, stats = validate_records(raw)

    db_path = ROOT / "data" / "inventory.db"
    if db_path.exists():
        db_path.unlink()
    connection = sqlite3.connect(db_path)
    connection.executescript((ROOT / "sql" / "schema.sql").read_text(encoding="utf-8"))
    clean.to_sql("inventory_records", connection, if_exists="append", index=False)
    daily = pd.read_sql_query(
        "SELECT record_date, SUM(units_sold) AS daily_units, "
        "ROUND(SUM(revenue), 2) AS daily_revenue FROM inventory_records "
        "GROUP BY record_date ORDER BY record_date",
        connection,
    )
    category = pd.read_sql_query(
        "SELECT category, SUM(units_sold) AS units_sold, "
        "ROUND(SUM(revenue), 2) AS revenue, SUM(stockout_flag) AS stockout_records "
        "FROM inventory_records GROUP BY category ORDER BY revenue DESC",
        connection,
    )
    connection.close()

    forecast_metrics, forecast_frame = forecast_daily_demand(daily, test_days=60)
    forecast_frame.to_csv(ROOT / "outputs" / "forecast_vs_actual.csv", index=False)
    recommendations = reorder_recommendations(clean)
    recommendations.to_csv(ROOT / "outputs" / "reorder_recommendations.csv", index=False)
    category.to_csv(ROOT / "outputs" / "category_summary.csv", index=False)

    figure, axis = plt.subplots(figsize=(11, 4.6))
    axis.plot(pd.to_datetime(forecast_frame["record_date"]),
              forecast_frame["actual_units"], label="Actual", linewidth=2)
    axis.plot(pd.to_datetime(forecast_frame["record_date"]),
              forecast_frame["ridge_forecast"], label="Ridge forecast", linewidth=2)
    axis.plot(pd.to_datetime(forecast_frame["record_date"]),
              forecast_frame["moving_average_forecast"],
              label="7-day moving average", linewidth=1.5, linestyle="--")
    axis.set_title("Daily demand forecast vs actual (synthetic data, held-out 60 days)")
    axis.set_ylabel("Units sold per day")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(ROOT / "outputs" / "forecast_vs_actual.png", dpi=160)
    figure.savefig(ROOT / "outputs" / "forecast_vs_actual.svg")
    plt.close(figure)

    summary = {
        "data_note": "Fully synthetic inventory records generated in December 2026.",
        "records": int(len(clean)),
        "date_range": [str(clean["record_date"].min()), str(clean["record_date"].max())],
        "validation": stats,
        "total_units_sold": int(clean["units_sold"].sum()),
        "total_revenue_synthetic": round(float(clean["revenue"].sum()), 2),
        "stockout_records": int(clean["stockout_flag"].sum()),
        "forecast": forecast_metrics,
        "reorder_lines": int(len(recommendations)),
        "lines_needing_reorder": int((recommendations["recommended_order_qty"] > 0).sum()),
        "estimated_total_reorder_cost_synthetic": round(
            float(recommendations["estimated_order_cost"].sum()), 2
        ),
        "original_project_note": (
            "The original iNeuron project reported $50K inventory cost reduction. "
            "That figure is not reproduced or claimed by this synthetic rebuild."
        ),
    }
    with open(ROOT / "outputs" / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
