from __future__ import annotations

import pytest

from drift_monitor.entity_key import EntityKey

def test_parse_valid_entity_key() -> None:
    key = "AMF_v2::RegionA::N11"
    parsed = EntityKey.parse(key)
    assert parsed.component == "AMF"
    assert parsed.version == "v2"
    assert parsed.region == "RegionA"
    assert parsed.interface == "N11"
    assert parsed.raw == key
    # round-trip
    assert str(parsed) == key

def test_parse_invalid_format_missing_version() -> None:
    bad_key = "AMF::RegionA::N11"
    with pytest.raises(ValueError, match="Invalid entity_key format"):
        EntityKey.parse(bad_key)

def test_parse_invalid_format_missing_section() -> None:
    bad_key = "AMF_v2::RegionA"
    with pytest.raises(ValueError, match="Invalid entity_key format"):
        EntityKey.parse(bad_key)

def test_parse_invalid_format_extra_separator() -> None:
    bad_key = "AMF_v2:RegionA::N11"
    with pytest.raises(ValueError, match="Invalid entity_key format"):
        EntityKey.parse(bad_key)

def test_parse_invalid_format_wrong_underscore() -> None:
    bad_key = "AMFv2::RegionA::N11"
    with pytest.raises(ValueError, match="Invalid entity_key format"):
        EntityKey.parse(bad_key)
