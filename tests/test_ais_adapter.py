"""AIS adapter tests use mocked provider responses only."""

import unittest
from unittest.mock import Mock

import requests

from exceptions import ScrapingError
from ais.adapter import AISDataAdapter


class AISAdapterTests(unittest.TestCase):
    def test_normalizes_authorized_json_records_and_passes_token(self) -> None:
        session = Mock(spec=requests.Session)
        response = Mock()
        response.json.return_value = {"vessels": [{
            "name": "Ocean Star", "imo_number": "9876543",
            "mmsi_number": "123456789", "draught": "10 ft", "eta": None,
        }]}
        session.get.return_value = response
        adapter = AISDataAdapter(
            "https://provider.invalid/vessels", "secret", session=session
        )
        result = adapter.fetch()
        session.get.assert_called_once_with(
            "https://provider.invalid/vessels",
            headers={"Accept": "application/json", "Authorization": "Bearer secret"},
            timeout=15.0,
        )
        self.assertEqual(result[0]["imo"], "IMO 9876543")
        self.assertEqual(result[0]["mmsi"], "123456789")
        self.assertAlmostEqual(result[0]["draft"], "3.048 m")
        self.assertIsNone(result[0]["scheduled_arrival"])

    def test_missing_endpoint_and_unavailable_source_are_reported(self) -> None:
        with self.assertRaisesRegex(ScrapingError, "AIS_API_URL"):
            AISDataAdapter(endpoint="").fetch()
        session = Mock(spec=requests.Session)
        session.get.side_effect = requests.ConnectionError("offline")
        with self.assertRaisesRegex(ScrapingError, "unavailable"):
            AISDataAdapter("https://provider.invalid", session=session).fetch()

        timeout_session = Mock(spec=requests.Session)
        timeout_session.get.side_effect = requests.Timeout("provider timed out")
        with self.assertRaisesRegex(ScrapingError, "unavailable"):
            AISDataAdapter("https://provider.invalid", session=timeout_session).fetch()

    def test_invalid_top_level_json_shape_is_reported(self) -> None:
        session = Mock(spec=requests.Session)
        response = Mock()
        response.json.return_value = {"results": []}
        session.get.return_value = response
        with self.assertRaisesRegex(ScrapingError, "contain a"):
            AISDataAdapter("https://provider.invalid", session=session).fetch()

    def test_invalid_records_are_skipped_and_missing_fields_stay_none(self) -> None:
        session = Mock(spec=requests.Session)
        response = Mock()
        response.json.return_value = [
            {"name": "Sparse Vessel"},
            {"name": "Bad IMO", "imo": "1234568"},
        ]
        session.get.return_value = response
        rows = AISDataAdapter("https://provider.invalid", session=session).fetch()
        self.assertEqual(len(rows), 1)
        self.assertTrue(all(rows[0][field] is None for field in (
            "imo", "mmsi", "draft", "scheduled_arrival", "actual_arrival"
        )))

    def test_aishub_format_and_extra_position_fields(self) -> None:
        session = Mock(spec=requests.Session)
        response = Mock()
        response.json.return_value = [["ERROR", "MMSI"], [{
            "MMSI": 123456789, "IMO": 9876543, "NAME": "Ocean Star",
            "LATITUDE": 13.1, "LONGITUDE": 80.3, "SOG": 4.2, "COG": 91,
            "NAVSTAT": 0, "DRAUGHT": 8.4, "DEST": "Chennai", "ETA": "",
        }]]
        session.get.return_value = response
        result = AISDataAdapter("https://configured.example/api", "token",
                                session=session, provider="aishub").fetch()[0]
        self.assertEqual(result["current_position"], {"latitude": 13.1, "longitude": 80.3})
        self.assertEqual(result["destination"], "Chennai")
        self.assertEqual(result["speed_knots"], 4.2)
        self.assertEqual(session.get.call_args.kwargs["params"], {"username": "token"})

    def test_datalastic_and_vesselfinder_shapes(self) -> None:
        for provider, payload in (
            ("datalastic", {"data": {"name": "One", "mmsi": 123456789,
                                       "current_lat": 1.0, "current_lon": 2.0}}),
            ("vesselfinder", [{"AIS": {"NAME": "Two", "MMSI": 123456789,
                                       "LATITUDE": 1.0, "LONGITUDE": 2.0}}]),
        ):
            session = Mock(spec=requests.Session)
            response = Mock(); response.json.return_value = payload
            session.get.return_value = response
            rows = AISDataAdapter("https://configured.example/api", "secret",
                                  session=session, provider=provider).fetch()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["current_position"]["latitude"], 1.0)


if __name__ == "__main__":
    unittest.main()
