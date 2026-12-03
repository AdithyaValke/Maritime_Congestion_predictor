"""Central configuration for scheduled port collection."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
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

    @property
    def enabled(self) -> bool:
        """Whether an endpoint is configured."""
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
) -> LiveConfig:
    """Load source configuration, with environment variables taking priority."""
    env = {**_read_dotenv(PROJECT_ROOT / ".env"), **dict(environ or os.environ)}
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
        "JNPT": ("JNPA public daily berthing report", "JNPT_SCHEDULE_URL"),
        "Chennai": ("Chennai Port public schedule", "CHENNAI_SCHEDULE_URL"),
    }
    for key, (fallback_terminal, env_key) in defaults.items():
        item = ports.get(key, {})
        if not isinstance(item, dict):
            raise ValueError(f"Port configuration for {key} must be an object")
        endpoint = env.get(env_key, item.get("url"))
        capacity = item.get("berth_capacity")
        sources[key.casefold()] = PortSource(
            port=str(item.get("port_name", key)),
            terminal_name=str(item.get("terminal_name", fallback_terminal)),
            endpoint=str(endpoint).strip() if endpoint else None,
            berth_capacity=int(capacity) if capacity is not None else None,
            timezone=str(item.get("timezone", "Asia/Kolkata")),
        )

    def value(name: str, key: str, cast: type, default: object) -> object:
        config_value = raw.get(key, default)
        return cast(env[name]) if name in env else cast(config_value)

    storage = Path(env.get("MARITIME_STORAGE_DIR", str(
        raw.get("storage_dir", PROJECT_ROOT)
    ))).expanduser()
    log_dir = Path(env.get("MARITIME_LOG_DIR", str(
        raw.get("log_dir", PROJECT_ROOT / "logs")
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
    )
    if result.interval_seconds < 30:
        raise ValueError("Scrape interval must be at least 30 seconds")
    if result.timeout_seconds <= 0 or result.retry_count < 0:
        raise ValueError("Timeout must be positive and retry count non-negative")
    if result.dashboard_refresh_seconds < 5:
        raise ValueError("Dashboard refresh interval must be at least 5 seconds")
    return result

