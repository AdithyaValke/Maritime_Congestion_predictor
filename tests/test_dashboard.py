"""Dashboard data and Streamlit integration checks."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.data_service import (
    generate_synthetic_data,
    load_included_data,
    prepare_dataframe,
    reporting_window,
)


class DashboardDataTests(unittest.TestCase):
    def test_included_data_loads_and_prepares_analytics(self) -> None:
        records = load_included_data()
        frame = prepare_dataframe(records)
        self.assertEqual(len(records), 5)
        self.assertIn("arrival_delay_hours", frame)
        self.assertIn("turnaround_time_hours", frame)
        self.assertEqual(set(frame["port"]), {"Chennai", "JNPT"})
        self.assertIsNotNone(reporting_window(records))

    def test_synthetic_data_contains_prediction_and_berth_fields(self) -> None:
        records = generate_synthetic_data(count=12, seed=7)
        self.assertEqual(len(records), 12)
        self.assertTrue(all(row["waiting_time_hours"] >= 0 for row in records))
        self.assertTrue(all(row["actual_berth_start"] for row in records))
        self.assertTrue(all(isinstance(row["draft"], str) for row in records))
        self.assertEqual(set(row["port"] for row in records), {"JNPT", "Chennai"})

    def test_streamlit_app_runs_with_included_dataset(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn(
            "Maritime Port Congestion Predictor",
            [element.value for element in app.title],
        )
        self.assertEqual(len(app.tabs), 8)
        self.assertIn("Live Monitoring", [tab.label for tab in app.tabs])
        self.assertFalse(any("error" in item.value.casefold() for item in app.error))


if __name__ == "__main__":
    unittest.main()
