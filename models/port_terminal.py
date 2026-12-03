"""Configuration model for a port terminal."""

from dataclasses import dataclass
from typing import Any, Mapping

from exceptions import DataValidationError


@dataclass(frozen=True, slots=True)
class PortTerminal:
    """Describe a terminal and the number of berths it can operate."""

    port_name: str
    terminal_name: str
    berth_capacity: int | None
    endpoint: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.port_name, str) or not self.port_name.strip():
            raise DataValidationError("port_name cannot be empty")
        if not isinstance(self.terminal_name, str) or not self.terminal_name.strip():
            raise DataValidationError("terminal_name cannot be empty")
        if (
            self.berth_capacity is not None
            and (
                isinstance(self.berth_capacity, bool)
                or not isinstance(self.berth_capacity, int)
                or self.berth_capacity <= 0
            )
        ):
            raise DataValidationError(
                "berth_capacity must be a positive integer or None"
            )
        if self.endpoint is not None and (
            not isinstance(self.endpoint, str) or not self.endpoint.strip()
        ):
            raise DataValidationError(
                "endpoint must be a non-empty URL when provided"
            )

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> "PortTerminal":
        """Build terminal configuration from a mapping."""
        try:
            port_name = config["port_name"]
            terminal_name = config["terminal_name"]
            if not isinstance(port_name, str) or not port_name.strip():
                raise ValueError("port_name must be a non-empty string")
            if not isinstance(terminal_name, str) or not terminal_name.strip():
                raise ValueError("terminal_name must be a non-empty string")
            capacity = config.get("berth_capacity")
            if capacity is not None:
                if isinstance(capacity, bool):
                    raise ValueError("berth_capacity cannot be a boolean")
                if isinstance(capacity, float) and not capacity.is_integer():
                    raise ValueError("berth_capacity must be a whole number")
                capacity = int(capacity)
            return cls(
                port_name=port_name,
                terminal_name=terminal_name,
                berth_capacity=capacity,
                endpoint=config.get("endpoint"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DataValidationError(f"Invalid terminal configuration: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible terminal configuration."""
        return {
            "port_name": self.port_name,
            "terminal_name": self.terminal_name,
            "berth_capacity": self.berth_capacity,
            "endpoint": self.endpoint,
        }
