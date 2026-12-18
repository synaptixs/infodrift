"""EntityKey parsing and validation for drift_monitor entities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import re

@dataclass(frozen=True)
class EntityKey:
    component: str
    version: str
    region: str
    interface: str
    raw: str

    @staticmethod
    def parse(s: str) -> EntityKey:
        # Format: <Component>_<Version>::<Region>::<Interface>
        pattern = (
            r"^(?P<component>[A-Za-z0-9]+)_(?P<version>[A-Za-z0-9]+)"
            r"::(?P<region>[A-Za-z0-9]+)"
            r"::(?P<interface>[A-Za-z0-9_]+)$"
        )
        m = re.match(pattern, s)
        if not m:
            raise ValueError(
                f"Invalid entity_key format: {s!r}. Expected '<Component>_<Version>::<Region>::<Interface>'."
            )
        return EntityKey(
            component=m.group("component"),
            version=m.group("version"),
            region=m.group("region"),
            interface=m.group("interface"),
            raw=s,
        )

    def __str__(self) -> str:
        return self.raw
