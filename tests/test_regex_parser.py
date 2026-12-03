"""Tests for maritime regex extraction and validation."""

from datetime import datetime, timezone
import unittest

from exceptions import DataValidationError
from parser.regex_parser import (
    FieldValidationError,
    MaritimeParseError,
    MaritimeRegexParser,
    VesselParser,
)


class MaritimeRegexParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = MaritimeRegexParser()

    def test_valid_fields_with_separators_and_whitespace(self) -> None:
        text = """
        IMO  : 987-6543
        MMSI = 123 456 789
        Vessel Draft - 12.5 metres
        ETA: 2026-12-01 08:00
        ETD # 2026-12-01T16:30:00Z
        """
        parsed = self.parser.parse(text)
        self.assertEqual(parsed["imo"], "9876543")
        self.assertEqual(parsed["mmsi"], "123456789")
        self.assertEqual(parsed["draft"], 12.5)
        self.assertEqual(parsed["eta"], datetime(2026, 12, 1, 8, tzinfo=timezone.utc))
        self.assertEqual(
            parsed["etd"], datetime(2026, 12, 1, 16, 30, tzinfo=timezone.utc)
        )

    def test_supported_timestamp_formats_are_aware(self) -> None:
        values = (
            ("ETA: 2026-12-01 08:00", datetime(2026, 12, 1, 8)),
            ("ETA: 01/12/2026 08:00", datetime(2026, 12, 1, 8)),
            ("ETA: 2026-12-01T08:00:00Z", datetime(2026, 12, 1, 8)),
            ("ETA: 01 Dec 2026 08:00", datetime(2026, 12, 1, 8)),
        )
        for text, expected in values:
            with self.subTest(text=text):
                result = self.parser.extract_eta(text)
                self.assertEqual(result, expected.replace(tzinfo=timezone.utc))
                self.assertIsNotNone(result.tzinfo)

    def test_draft_units_are_normalized_to_metres(self) -> None:
        self.assertAlmostEqual(self.parser.extract_draft("Draft: 10 ft"), 3.048)
        self.assertEqual(self.parser.extract_draft("Draft = 12,5 m"), 12.5)

    def test_missing_values_are_none(self) -> None:
        parsed = self.parser.parse("No schedule information available")
        self.assertEqual(
            parsed,
            {"imo": None, "mmsi": None, "draft": None, "eta": None, "etd": None},
        )

    def test_invalid_imo_mmsi_and_draft_have_structured_issues(self) -> None:
        cases = (
            ("IMO: 9876542", "imo", "invalid_check_digit"),
            ("MMSI: 12345", "mmsi", "invalid_format"),
            ("Draft: -1 m", "draft", "out_of_range"),
            ("Draft: 0 m", "draft", "out_of_range"),
        )
        for text, field, code in cases:
            with self.subTest(text=text):
                with self.assertRaises(FieldValidationError) as raised:
                    getattr(self.parser, f"extract_{field}")(text)
                self.assertEqual(raised.exception.field, field)
                self.assertEqual(raised.exception.to_dict()["code"], code)

    def test_impossible_or_incomplete_timestamps_are_rejected(self) -> None:
        for text in (
            "ETA: 31/02/2026 08:00",
            "ETD: 2026-12-01",
            "ETA: 2026-13-01T08:00:00Z",
        ):
            with self.subTest(text=text):
                with self.assertRaises(FieldValidationError):
                    extractor = (
                        self.parser.extract_eta
                        if text.startswith("ETA")
                        else self.parser.extract_etd
                    )
                    extractor(text)

    def test_parse_aggregates_errors_and_supports_noisy_same_line_input(self) -> None:
        parsed = self.parser.parse(
            "Vessel=Aster; IMO:9876543 MMSI:123456789 Draft:8m "
            "ETA:01 Dec 2026 08:00 ETD:01 Dec 2026 14:00 extra notes"
        )
        self.assertEqual(parsed["imo"], "9876543")
        self.assertEqual(parsed["mmsi"], "123456789")
        self.assertEqual(parsed["draft"], 8.0)
        self.assertEqual(parsed["eta"].hour, 8)
        self.assertEqual(parsed["etd"].hour, 14)

        with self.assertRaises(MaritimeParseError) as raised:
            self.parser.parse("IMO: 123 MMSI: 123 Draft: nope ETA: 31/02/2026 08:00")
        self.assertEqual(
            {issue.field for issue in raised.exception.issues},
            {"imo", "mmsi", "draft", "eta"},
        )
        self.assertEqual(len(raised.exception.to_dict()["errors"]), 4)

    def test_original_name_remains_available(self) -> None:
        self.assertIs(VesselParser, MaritimeRegexParser)
        self.assertTrue(issubclass(FieldValidationError, DataValidationError))


if __name__ == "__main__":
    unittest.main()
