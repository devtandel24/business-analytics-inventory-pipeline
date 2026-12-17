import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from generate_data import generate_records
from run_pipeline import forecast_daily_demand, reorder_recommendations, validate_records


class TestBusinessAnalyticsRebuild(unittest.TestCase):
    def test_generator_count_and_determinism(self):
        first = generate_records(20000, seed=42)
        second = generate_records(20000, seed=42)
        self.assertEqual(len(first), 20000)
        self.assertTrue(first.equals(second))
        self.assertFalse(first.duplicated(subset=["record_date", "store", "sku"]).any())

    def test_validation_rejects_bad_rows(self):
        frame = generate_records(1000, seed=1)
        bad = frame.iloc[:5].copy()
        bad["units_sold"] = -3
        bad["record_date"] = "2999-01-01"
        combined = pd.concat([frame, bad], ignore_index=True)
        clean, stats = validate_records(combined)
        self.assertEqual(len(clean), 1000)
        self.assertEqual(stats["input_rows"], 1005)

    def test_forecast_shapes_and_metrics(self):
        frame = generate_records(20000, seed=42)
        clean, _ = validate_records(frame)
        daily = (
            clean.groupby("record_date")["units_sold"].sum()
            .rename("daily_units").reset_index()
        )
        metrics, forecast = forecast_daily_demand(daily, test_days=60)
        self.assertEqual(len(forecast), 60)
        self.assertGreater(metrics["ridge_regression"]["mae"], 0)
        self.assertGreater(metrics["moving_average_7d_baseline"]["mae"], 0)

    def test_reorder_recommendations_are_non_negative(self):
        clean, _ = validate_records(generate_records(5000, seed=4))
        recommendations = reorder_recommendations(clean)
        self.assertGreater(len(recommendations), 0)
        self.assertTrue((recommendations["recommended_order_qty"] >= 0).all())
        self.assertTrue((recommendations["estimated_order_cost"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
