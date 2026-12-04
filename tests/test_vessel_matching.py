"""Matching tests use explicitly constructed fixtures, not live observations."""

import unittest

from ais.matching import match_vessels, merge_vessel_records


class VesselMatchingTests(unittest.TestCase):
    def test_imo_then_mmsi_and_ambiguous_names(self):
        ports = [
            {"vessel_name": "Same Name", "imo": "IMO 1234567", "actual_arrival": "actual"},
            {"vessel_name": "Second", "mmsi": "123456789"},
            {"vessel_name": "Ambiguous"}, {"vessel_name": "Ambiguous"},
        ]
        ais = [
            {"vessel_name": "Other", "imo": "1234567", "estimated_arrival": "eta"},
            {"vessel_name": "Second", "mmsi": "123456789"},
            {"vessel_name": "Ambiguous"},
        ]
        self.assertEqual(match_vessels(ports, ais), [(0, 0), (1, 1)])
        result = merge_vessel_records(ports, ais)
        self.assertEqual(result[0]["actual_arrival"], "actual")
        self.assertEqual(result[0]["estimated_arrival"], "eta")
        self.assertEqual(result[0]["field_provenance"]["estimated_arrival"]["observation_type"], "estimated")


if __name__ == "__main__":
    unittest.main()
