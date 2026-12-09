"""Chart evidence selection never changes backend calls, metrics or stored rows."""

import unittest

import pandas as pd

from dashboard.call_records import derive_paradip_calls
from dashboard.ui_charts import (
    berth_start_activity, terminal_activity, terminal_turnaround, waiting_distribution,
)
from evaluation.metrics import average_turnaround_time, regex_extraction_precision


def call(**changes):
    return {"port": "Paradip", "vessel_name": "Alpha", "terminal_name": "North",
            "source_name": "Paradip Daily Traffic Report", "berth": "N1",
            "actual_arrival": "2026-12-01T00:00:00Z",
            "actual_berth_start": "2026-12-01T02:00:00Z",
            "actual_departure": "2026-12-01T12:00:00Z", **changes}


class ChartEvidenceTests(unittest.TestCase):
    def test_repeated_snapshots_count_once_as_events_and_calls(self):
        rows = [call(report_timestamp=f"2026-12-0{day}T15:00:00Z", source_url=f"https://example.test/{day}")
                for day in (1, 2, 3)]
        frame = pd.DataFrame(rows)
        original = frame.copy(deep=True)
        self.assertEqual(sum(terminal_activity(frame).data[0].x), 3)
        self.assertEqual(sum(berth_start_activity(frame).data[0].y), 1)
        for calls in (frame, pd.DataFrame(derive_paradip_calls(rows))):
            wait = waiting_distribution(calls)
            self.assertEqual(wait.layout.meta["eligible_calls"], 1)
            self.assertEqual(list(wait.data[0].x), [2])
            att = terminal_turnaround(calls)
            self.assertEqual(list(att.data[0].x), [12])
            self.assertEqual(int(att.data[0].customdata[0][0]), 1)
        pd.testing.assert_frame_equal(frame, original)

    def test_separate_calls_and_ports_are_not_collapsed_by_name(self):
        frame = pd.DataFrame([call(), call(port="JNPT"), call(
            actual_arrival="2026-12-02T00:00:00Z",
            actual_berth_start="2026-12-02T03:00:00Z",
            actual_departure="2026-12-02T18:00:00Z")])
        self.assertEqual(sum(berth_start_activity(frame).data[0].y), 3)
        self.assertEqual(waiting_distribution(frame).layout.meta["eligible_calls"], 3)
        self.assertEqual(sum(row[0] for row in terminal_turnaround(frame).data[0].customdata), 3)

    def test_waits_use_actual_pairs_not_explicit_labels_or_estimates(self):
        rows = [call(waiting_time_hours=999),
                call(vessel_name="Missing", actual_arrival=None, waiting_time_hours=99),
                call(vessel_name="Bad", actual_berth_start="invalid"),
                call(vessel_name="Negative", actual_berth_start="2026-11-30"),
                call(vessel_name="Estimate", field_observation_types={"actual_berth_start": "estimated"})]
        chart = waiting_distribution(pd.DataFrame(rows))
        self.assertEqual(list(chart.data[0].x), [2])
        self.assertEqual(chart.layout.meta["eligible_calls"], 1)

    def test_terminal_att_reuses_metric_and_excludes_incomplete_terminals(self):
        complete = [call(), call(vessel_name="Beta", actual_departure="2026-12-01T18:00:00Z")]
        rows = complete + [call(terminal_name="Empty", actual_departure=None),
                           call(terminal_name="Estimated", field_observation_types={"actual_departure": "scheduled"}),
                           call(terminal_name="Invalid", actual_departure="2026-11-30")]
        figure = terminal_turnaround(pd.DataFrame(rows))
        expected = average_turnaround_time(complete)
        self.assertEqual(list(figure.data[0].x), [expected.value])
        self.assertEqual(int(figure.data[0].customdata[0][0]), expected.details["valid_turnaround_records"])
        self.assertEqual(list(figure.data[0].y), ["North (PARADIP)"])

    def test_conflicting_or_unidentifiable_evidence_is_not_counted(self):
        frame = pd.DataFrame([call(), call(actual_berth_start="2026-12-01T03:00:00Z",
                                           actual_departure="2026-12-01T15:00:00Z")])
        self.assertIsNone(waiting_distribution(frame))
        self.assertIsNone(terminal_turnaround(frame))
        self.assertIsNone(berth_start_activity(pd.DataFrame([call(vessel_name=None)])))
        self.assertIsNone(terminal_turnaround(pd.DataFrame([call(), call(terminal_name="South")])))

    def test_backend_matching_can_supply_calls_without_chart_side_joining(self):
        rows = [call(actual_departure=None), call(actual_arrival=None, actual_berth_start=None)]
        self.assertIsNone(terminal_turnaround(pd.DataFrame(rows)))
        matched = derive_paradip_calls(rows)
        self.assertEqual(len(matched), 1)
        self.assertEqual(list(terminal_turnaround(pd.DataFrame(matched)).data[0].x), [12])

    def test_original_metric_definitions_remain_available(self):
        labels = [{"imo": "1234567", "eta": "2026-12-01T00:00:00Z"}]
        result = regex_extraction_precision(labels, labels, ground_truth_verified=True)
        self.assertEqual(result.value, 100)
        self.assertFalse(regex_extraction_precision(None, None).available)
        # ATT still measures actual departure minus actual arrival (not berth start).
        self.assertEqual(average_turnaround_time([call()]).value, 12)
        charts = [build(pd.DataFrame([call()])) for build in (
            terminal_activity, berth_start_activity, waiting_distribution, terminal_turnaround)]
        self.assertEqual({figure.layout.height for figure in charts}, {360})
