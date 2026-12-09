"""Central configuration for scheduled port collection."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_FILE = PROJECT_ROOT / "config" / "live_sources.json"


@dataclass(frozen=True, slots=True)
class PortSource:
    """Public source settings for one port."""

    port: str
    terminal_name: str
    endpoint: str | None
    berth_capacity: int | None = None
    timezone: str = "Asia/Kolkata"
    status_report_endpoint: str | None = None
    port_id: str | None = None
    country: str = "India"
    port_code: str | None = None
    scraper_class: str | None = None
    enabled_for_collection: bool = True
    discovery_url: str | None = None
    configuration_status: str = "configured"

    @property
    def enabled(self) -> bool:
        """Whether an endpoint is configured."""
        return bool(self.enabled_for_collection and self.endpoint and self.endpoint.strip())

    @property
    def configured(self) -> bool:
        return bool(self.endpoint and self.endpoint.strip())


@dataclass(frozen=True, slots=True)
class LiveConfig:
    """Runtime settings loaded from JSON and environment variables."""

    sources: Mapping[str, PortSource]
    interval_seconds: int = 300
    timeout_seconds: float = 15.0
    retry_count: int = 3
    retry_delay_seconds: float = 0.5
    min_request_interval_seconds: float = 1.0
    user_agent: str = "MaritimeCongestionPredictor/1.0 (public schedule collector)"
    storage_dir: Path = PROJECT_ROOT
    dashboard_refresh_seconds: int = 30
    log_dir: Path = PROJECT_ROOT / "logs"
    ais_endpoint: str | None = None
    ais_token: str | None = field(default=None, repr=False)
    ais_provider: str = "generic"
    cloud_mode: bool = False


def _read_dotenv(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE entries without overriding process variables."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def load_config(
    source_file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    secrets: Mapping[str, object] | None = None,
    cloud_mode: bool = False,
) -> LiveConfig:
    """Load JSON, optional Streamlit secrets, and environment overrides."""
    secret_values: dict[str, str] = {}
    if secrets:
        section = secrets.get("maritime", {})
        for values in (section, secrets):
            if isinstance(values, Mapping):
                secret_values.update({str(key): str(value) for key, value in values.items()
                                      if isinstance(value, (str, int, float, bool))})
    env = {**_read_dotenv(PROJECT_ROOT / ".env"), **secret_values,
           **dict(os.environ if environ is None else environ)}
    cloud_mode = cloud_mode or env.get("MARITIME_DEPLOYMENT", "").casefold() in {"cloud", "streamlit_cloud"}
    config_path = Path(source_file or env.get(
        "MARITIME_SOURCE_CONFIG", str(DEFAULT_SOURCE_FILE)
    ))
    raw: dict[str, object] = {}
    if config_path.exists():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("Live source configuration must be a JSON object")
        raw = loaded

    ports = raw.get("ports", {})
    if not isinstance(ports, dict):
        raise ValueError("The 'ports' config entry must be an object")
    sources: dict[str, PortSource] = {}
    defaults = {
        "jnpt": ("JNPT", "India", "INNSA", "JNPA public daily berthing report", "JNPT_SCHEDULE_URL", "JNPTScraper", True),
        "chennai": ("Chennai", "India", "INMAA", "Chennai Port public schedule", "CHENNAI_SCHEDULE_URL", "ChennaiScraper", True),
        "paradip": ("Paradip", "India", None, "Paradip Port Authority Daily Traffic Report", "PARADIP_SCHEDULE_URL", "ParadipScraper", True),
    }
    configured_items = {str(k).casefold(): v for k, v in ports.items()}
    for key, (fallback_name, fallback_country, fallback_code, fallback_terminal, env_key, scraper_name, enabled_default) in defaults.items():
        item = configured_items.get(key, {})
        if not isinstance(item, dict):
            raise ValueError(f"Port configuration for {fallback_name} must be an object")
        endpoint = env.get(env_key, item.get("url"))
        capacity = item.get("berth_capacity")
        sources[key] = PortSource(
            port=str(item.get("port_name", fallback_name)),
            terminal_name=str(item.get("terminal_name", fallback_terminal)),
            endpoint=str(endpoint).strip() if endpoint else None,
            berth_capacity=int(capacity) if capacity is not None else None,
            timezone=str(item.get("timezone", "Asia/Kolkata")),
            status_report_endpoint=(str(item.get("status_report_url")).strip()
                                   if item.get("status_report_url") else None),
            port_id=str(item.get("id", key)),
            country=str(item.get("country", fallback_country)),
            port_code=str(item.get("port_code", fallback_code)) if item.get("port_code", fallback_code) else None,
            scraper_class=item.get("scraper_class", scraper_name),
            enabled_for_collection=bool(item.get("enabled", enabled_default)),
            discovery_url=item.get("discovery_url"),
            configuration_status=str(item.get(
                "configuration_status", "configured" if endpoint else "not_configured"
            )),
        )
    # Configured future registrations are retained centrally even before a
    # scraper class is supplied; they remain inactive until both are present.
    for key, item in configured_items.items():
        if key in sources:
            continue
        if not isinstance(item, dict):
            raise ValueError(f"Port configuration for {key} must be an object")
        endpoint = item.get("url")
        sources[key] = PortSource(
            port=str(item.get("port_name", key.title())),
            terminal_name=str(item.get("terminal_name", "Public port schedule")),
            endpoint=str(endpoint).strip() if endpoint else None,
            berth_capacity=int(item["berth_capacity"]) if item.get("berth_capacity") is not None else None,
            timezone=str(item.get("timezone", "Asia/Kolkata")),
            port_id=str(item.get("id", key)),
            country=str(item.get("country", "Unknown")),
            port_code=str(item["port_code"]) if item.get("port_code") else None,
            scraper_class=item.get("scraper_class"),
            enabled_for_collection=bool(item.get("enabled", False)),
            discovery_url=item.get("discovery_url"),
            configuration_status=str(item.get("configuration_status", "not_configured")),
        )

    def value(name: str, key: str, cast: type, default: object) -> object:
        config_value = raw.get(key, default)
        return cast(env[name]) if name in env else cast(config_value)

    default_storage = Path(tempfile.gettempdir()) / "maritime_congestion_predictor" if cloud_mode else PROJECT_ROOT
    storage = Path(env.get("MARITIME_STORAGE_DIR", str(
        raw.get("storage_dir", default_storage)
    ))).expanduser()
    log_dir = Path(env.get("MARITIME_LOG_DIR", str(
        raw.get("log_dir", storage / "logs" if cloud_mode else PROJECT_ROOT / "logs")
    ))).expanduser()
    result = LiveConfig(
        sources=sources,
        interval_seconds=int(value(
            "MARITIME_SCRAPE_INTERVAL_SECONDS", "interval_seconds", int, 300
        )),
        timeout_seconds=float(value(
            "MARITIME_REQUEST_TIMEOUT_SECONDS", "timeout_seconds", float, 15.0
        )),
        retry_count=int(value("MARITIME_RETRY_COUNT", "retry_count", int, 3)),
        retry_delay_seconds=float(value(
            "MARITIME_RETRY_DELAY_SECONDS", "retry_delay_seconds", float, 0.5
        )),
        min_request_interval_seconds=float(value(
            "MARITIME_MIN_REQUEST_INTERVAL_SECONDS",
            "min_request_interval_seconds", float, 1.0
        )),
        user_agent=env.get(
            "MARITIME_USER_AGENT",
            str(raw.get(
                "user_agent",
                LiveConfig.__dataclass_fields__["user_agent"].default,
            )),
        ),
        storage_dir=storage,
        dashboard_refresh_seconds=int(value(
            "MARITIME_DASHBOARD_REFRESH_SECONDS",
            "dashboard_refresh_seconds", int, 30
        )),
        log_dir=log_dir,
        ais_endpoint=(env.get("AIS_API_URL") or "").strip() or None,
        ais_token=(env.get("AIS_API_TOKEN") or "").strip() or None,
        ais_provider=(env.get("AIS_API_PROVIDER") or "generic").strip().casefold(),
        cloud_mode=cloud_mode,
    )
    if result.interval_seconds < 30:
        raise ValueError("Scrape interval must be at least 30 seconds")
    if result.timeout_seconds <= 0 or result.retry_count < 0:
        raise ValueError("Timeout must be positive and retry count non-negative")
    if result.dashboard_refresh_seconds < 5:
        raise ValueError("Dashboard refresh interval must be at least 5 seconds")
    return result

