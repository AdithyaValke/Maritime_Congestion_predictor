"""Validate UI uploads and adapt CSV labels to the existing metric inputs.

No precision formula lives here. The evaluation backend receives the same
aligned extracted/verified structures used by the original JSON uploader.
"""

import csv
import io
import json
import re

import pandas as pd

CSV_COLUMNS = (
    "extracted_imo", "extracted_eta", "verified_imo", "verified_eta", "manually_verified",
)
CSV_TEMPLATE = (
    ",".join((*CSV_COLUMNS, "record_note")) + "\n"
    "1234567,2026-01-01T08:00:00Z,1234567,2026-01-01T08:00:00Z,false,"
    "FICTIONAL EXAMPLE - replace with independently reviewed official report data\n"
)


def _csv_payload(text):
    reader = csv.DictReader(io.StringIO(text), strict=True)
    columns = reader.fieldnames or []
    missing = [column for column in CSV_COLUMNS if column not in columns]
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing))
    if len(columns) != len(set(columns)):
        raise ValueError("CSV column names must be unique")
    extracted, verified, confirmations = [], [], []
    for number, row in enumerate(reader, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"CSV row {number}: number of cells does not match the header")
        flag = row["manually_verified"].strip().casefold()
        if flag not in {"true", "false"}:
            raise ValueError(f"CSV row {number}: manually_verified must be true or false")
        confirmations.append(flag == "true")
        extracted.append({field: row[f"extracted_{field}"].strip() or None for field in ("imo", "eta")})
        verified.append({field: row[f"verified_{field}"].strip() or None for field in ("imo", "eta")})
    return {"extracted": extracted, "verified": verified,
            "manually_verified": bool(confirmations) and all(confirmations)}


def _validate_rows(extracted, verified):
    if not extracted or not verified:
        raise ValueError("No label records supplied; include at least one extracted/verified row pair")
    if len(extracted) != len(verified):
        raise ValueError("Extracted and verified row counts differ; keep rows aligned in matching order")
    for number, pair in enumerate(zip(extracted, verified), start=1):
        for side, row in zip(("extracted", "verified"), pair):
            if not isinstance(row, dict):
                raise ValueError(f"Record {number}: {side} must be an object with imo and eta fields")
            for field in ("imo", "eta"):
                if field not in row:
                    raise ValueError(f"Record {number}: missing {side}.{field} field")
                value = row[field]
                if value is None or (isinstance(value, str) and not value.strip()):
                    raise ValueError(f"Record {number}: missing {side}.{field} evidence; do not omit source rows to obtain a score")
                if field == "imo":
                    valid = isinstance(value, (str, int)) and re.fullmatch(r"(?:IMO\s*)?\d{7}", str(value).strip(), re.IGNORECASE)
                    if not valid:
                        raise ValueError(f"Record {number}: invalid {side}.imo; use seven digits, optionally prefixed by IMO")
                elif not isinstance(value, str) or pd.isna(pd.to_datetime(value, utc=True, errors="coerce")):
                    raise ValueError(f"Record {number}: invalid {side}.eta; use a date/time such as 2026-01-01T08:00:00Z")


def _validate_mapping(extracted, verified, path="labels"):
    """Retain the legacy field-mapping format without changing its denominator."""
    if isinstance(extracted, dict):
        if not extracted or not isinstance(verified, dict):
            raise ValueError(f"{path}: expected non-empty aligned extracted and verified objects")
        for key, value in extracted.items():
            if key not in verified:
                raise ValueError(f"{path}: missing verified field {key}")
            _validate_mapping(value, verified[key], f"{path}.{key}")
    elif isinstance(extracted, list):
        if not extracted or not isinstance(verified, list) or len(extracted) != len(verified):
            raise ValueError(f"{path}: extracted and verified lists must be non-empty and aligned")
        for index, (value, label) in enumerate(zip(extracted, verified)):
            _validate_mapping(value, label, f"{path}[{index}]")
    elif isinstance(verified, (dict, list)):
        raise ValueError(f"{path}: verified field must be a scalar value or null")
    # Null legacy labels retain their backend meaning: confirmed absent fields.


def parse_verification_upload(content: bytes, filename: str = "labels.json") -> dict:
    """Reject malformed/incomplete uploads as a whole; never silently drop rows."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Use a UTF-8 encoded CSV or JSON file") from exc
    if not text.strip():
        raise ValueError("The uploaded file is empty")
    try:
        if filename.casefold().endswith(".csv"):
            payload = _csv_payload(text)
        else:
            payload = json.loads(text)
    except (csv.Error, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {('CSV' if filename.casefold().endswith('.csv') else 'JSON')} file: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("JSON must contain extracted, verified and manually_verified fields")
    missing = [field for field in ("extracted", "verified", "manually_verified") if field not in payload]
    if missing:
        raise ValueError("Missing JSON fields: " + ", ".join(missing))
    if not isinstance(payload["manually_verified"], bool):
        raise ValueError("manually_verified must be the boolean true or false")
    extracted, verified = payload["extracted"], payload["verified"]
    if isinstance(extracted, list) and isinstance(verified, list):
        _validate_rows(extracted, verified)
    elif isinstance(extracted, dict) and isinstance(verified, dict):
        _validate_mapping(extracted, verified)
    else:
        raise ValueError("Extracted and verified must both be row lists or both be legacy field objects")
    return payload
