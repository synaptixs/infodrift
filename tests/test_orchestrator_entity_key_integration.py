from __future__ import annotations

import pandas as pd
import pytest

from drift_monitor.monitoring.orchestrator import DriftOrchestrator

def make_train_df() -> pd.DataFrame:
    # PSIMonitor needs at least n_bins (default 10) training samples.
    return pd.DataFrame({
        "n11_latency_ms": [1.0, 2.5, 1.7, 3.2, 0.8, 2.1, 1.4, 2.9, 1.1, 3.6, 2.2, 1.9],
        "sbi_code": ["A", "B", "C"] * 4,
    })

def test_register_entity_good_entity_key() -> None:
    orch = DriftOrchestrator({})
    train_df = make_train_df()
    # valid extended format
    valid_key = "AMF_v2::RegionA::N11"
    orch.register_entity(
        entity_key=valid_key,
        train_features_df=train_df,
        numeric_features=["n11_latency_ms"],
        categorical_features=["sbi_code"],
    )
    state = orch.get_entity(valid_key)
    assert state.entity_key == valid_key

def test_register_entity_legacy_entity_key_allowed() -> None:
    orch = DriftOrchestrator({})
    train_df = make_train_df()
    # legacy format (lacking version part but allowed by fallback)
    legacy_key = "AMF::RegionA::N11"
    orch.register_entity(
        entity_key=legacy_key,
        train_features_df=train_df,
        numeric_features=["n11_latency_ms"],
        categorical_features=["sbi_code"],
    )
    state = orch.get_entity(legacy_key)
    assert state.entity_key == legacy_key

def test_register_entity_bad_key_rejected() -> None:
    orch = DriftOrchestrator({})
    train_df = make_train_df()
    # misses region or uses wrong separator
    bad_key = "AMF_v2:RegionA::N11"
    with pytest.raises(ValueError, match="Invalid entity_key format"):
        orch.register_entity(
            entity_key=bad_key,
            train_features_df=train_df,
            numeric_features=["n11_latency_ms"],
            categorical_features=["sbi_code"],
        )

def test_register_entity_bad_key_allowed_opt_in() -> None:
    orch = DriftOrchestrator({})
    train_df = make_train_df()
    bad_key = "AMF_v2:RegionA::N11"
    # Should succeed when allow_invalid_entity_key is True
    orch.register_entity(
        entity_key=bad_key,
        train_features_df=train_df,
        numeric_features=["n11_latency_ms"],
        categorical_features=["sbi_code"],
        allow_invalid_entity_key=True,
    )
    state = orch.get_entity(bad_key)
    assert state.entity_key == bad_key
