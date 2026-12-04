"""Conservative port-to-AIS matching and fill-only enrichment."""

from __future__ import annotations

import re
from typing import Any, Mapping


def _digits(value: Any) -> str:
    return re.sub(r"\D", "", str(value or ""))


def _name(value: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))


def match_vessels(port_records: list[Mapping[str, Any]],
                  ais_records: list[Mapping[str, Any]]) -> list[tuple[int, int]]:
    """Match by IMO, then MMSI, then names unique on both sides."""
    matches: list[tuple[int, int]] = []
    used_ais: set[int] = set()
    for port_i, port in enumerate(port_records):
        match = None
        imo = _digits(port.get("imo"))
        if imo:
            match = next((i for i, ais in enumerate(ais_records)
                          if i not in used_ais and _digits(ais.get("imo")) == imo), None)
        if match is None:
            mmsi = _digits(port.get("mmsi"))
            if mmsi:
                match = next((i for i, ais in enumerate(ais_records)
                              if i not in used_ais and _digits(ais.get("mmsi")) == mmsi), None)
        if match is None:
            name = _name(port.get("vessel_name"))
            p_count = sum(_name(x.get("vessel_name")) == name for x in port_records)
            a_count = sum(_name(x.get("vessel_name")) == name for x in ais_records)
            if name and p_count == 1 and a_count == 1:
                match = next((i for i, ais in enumerate(ais_records)
                              if i not in used_ais and _name(ais.get("vessel_name")) == name), None)
        if match is not None:
            matches.append((port_i, match))
            used_ais.add(match)
    return matches


def merge_vessel_records(port_records: list[Mapping[str, Any]],
                         ais_records: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Fill missing fields from AIS while preserving port values and provenance."""
    merged = [dict(record) for record in port_records]
    for port_i, ais_i in match_vessels(port_records, ais_records):
        port, ais = merged[port_i], ais_records[ais_i]
        provenance = dict(port.get("field_provenance") or {})
        for key, value in ais.items():
            if value is None or key in {"source_url", "source_name", "scraped_at", "observation_type", "event_timestamp"}:
                continue
            if port.get(key) is None:
                port[key] = value
                provenance[key] = {"source": ais.get("source_name"),
                                   "source_url": ais.get("source_url"),
                                   "scraped_at": ais.get("scraped_at"),
                                   "observation_type": "estimated"}
        field_types = dict(port.get("field_observation_types") or {})
        for key, kind in (ais.get("field_observation_types") or {}).items():
            if port.get(key) is not None and key not in field_types:
                field_types[key] = kind
        port["field_observation_types"] = field_types
        port["field_provenance"] = provenance
    return merged
