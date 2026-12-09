"""Upload validation and CSV adaptation, using the unchanged precision metric."""

import json
import unittest

from dashboard.verification_upload import CSV_COLUMNS, CSV_TEMPLATE, parse_verification_upload
from evaluation.metrics import regex_extraction_precision


def labels(**overrides):
    row = {"imo": "1234567", "eta": "2026-01-01T08:00:00Z"}
    return {"extracted": [dict(row)], "verified": [dict(row)],
            "manually_verified": True, **overrides}


class VerificationUploadTests(unittest.TestCase):
    def parse_json(self, payload):
        return parse_verification_upload(json.dumps(payload).encode())

    def test_csv_template_has_exact_columns_fictional_note_and_false_flag(self):
        self.assertEqual(CSV_TEMPLATE.splitlines()[0].split(","), [*CSV_COLUMNS, "record_note"])
        self.assertIn("FICTIONAL EXAMPLE", CSV_TEMPLATE)
        payload = parse_verification_upload(CSV_TEMPLATE.encode(), "template.csv")
        self.assertFalse(payload["manually_verified"])
        self.assertEqual(payload["extracted"], payload["verified"])
        self.assertFalse(regex_extraction_precision(payload["extracted"], payload["verified"],
                                                   ground_truth_verified=payload["manually_verified"]).available)

    def test_csv_maps_to_same_backend_inputs_as_json(self):
        csv = ",".join(CSV_COLUMNS) + "\n1234567,2026-01-01T08:00:00Z,1234567,2026-01-01T08:00:00Z,true\n"
        self.assertEqual(parse_verification_upload(csv.encode(), "labels.csv"), self.parse_json(labels()))
        self.assertEqual(parse_verification_upload(b"\xef\xbb\xbf" + csv.encode(), "labels.CSV"), labels())

    def test_empty_files_and_header_only_csv_rejected(self):
        for value, filename in ((b"", "labels.json"), (b" \n", "labels.csv"),
                                (",".join(CSV_COLUMNS).encode(), "labels.csv")):
            with self.subTest(filename=filename, value=value), self.assertRaisesRegex(ValueError, "empty|No label records"):
                parse_verification_upload(value, filename)
        with self.assertRaisesRegex(ValueError, "No label records"):
            self.parse_json(labels(extracted=[], verified=[]))

    def test_missing_columns_malformed_csv_and_invalid_flag_rejected(self):
        cases = [
            ("extracted_imo\n1234567\n", "Missing CSV columns"),
            (",".join(CSV_COLUMNS) + "\n1234567,too,few\n", "number of cells"),
            (",".join(CSV_COLUMNS) + "\n1234567,date,1234567,date,yes\n", "true or false"),
            (",".join((*CSV_COLUMNS, "extracted_imo")), "unique"),
        ]
        for text, message in cases:
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                parse_verification_upload(text.encode(), "labels.csv")

    def test_json_structure_alignment_and_records_validated(self):
        cases = [([], "JSON must contain"), ({}, "Missing JSON fields"),
                 (labels(manually_verified="true"), "boolean"),
                 (labels(verified=[]), "No label records"),
                 (labels(verified=labels()["verified"] * 2), "row counts differ"),
                 (labels(extracted=["bad"]), "must be an object"),
                 (labels(extracted=[{"imo": "1234567"}]), "missing extracted.eta"),
                 (labels(extracted=[{"imo": "1234567", "eta": None}]), "missing extracted.eta evidence"),
                 (labels(verified=[{"imo": "bad", "eta": "2026-01-01"}]), "invalid verified.imo"),
                 (labels(verified=[{"imo": "1234567", "eta": "not a date"}]), "invalid verified.eta")]
        for payload, message in cases:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, message):
                self.parse_json(payload)

    def test_invalid_json_and_encoding_have_actionable_errors(self):
        for content, message in ((b"{", "Invalid JSON"), (b"\xff", "UTF-8")):
            with self.assertRaisesRegex(ValueError, message):
                parse_verification_upload(content)

    def test_mixed_manual_flags_do_not_claim_full_verification(self):
        csv = CSV_TEMPLATE.replace("false", "true") + CSV_TEMPLATE.splitlines()[1] + "\n"
        self.assertFalse(parse_verification_upload(csv.encode(), "labels.csv")["manually_verified"])

    def test_legacy_mapping_keeps_field_denominator_and_null_label_semantics(self):
        payload = self.parse_json(labels(extracted={"imo": "IMO 1234567", "eta": "2026-01-01"},
                                         verified={"imo": "1234567", "eta": None}))
        result = regex_extraction_precision(payload["extracted"], payload["verified"], ground_truth_verified=True)
        self.assertEqual(result.value, 50)
        self.assertEqual(result.details["total_extracted_values"], 2)
        with self.assertRaisesRegex(ValueError, "missing verified field"):
            self.parse_json(labels(extracted={"imo": "1234567"}, verified={"eta": None}))

    def test_real_zero_is_preserved_for_valid_but_incorrect_extraction(self):
        payload = self.parse_json(labels(verified=[{"imo": "7654321", "eta": "2026-01-02T08:00:00Z"}]))
        result = regex_extraction_precision(payload["extracted"], payload["verified"], ground_truth_verified=True)
        self.assertTrue(result.available)
        self.assertEqual(result.value, 0)
        self.assertEqual(result.details["total_raw_rows"], 1)
