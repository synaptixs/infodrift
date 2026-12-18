"""Entity registration and impact ranking logic for feature drift/importance."""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from drift_monitor.feature_impact import (
    get_feature_importance_from_model,
    compute_feature_impact_ranking,
)
from drift_monitor.monitoring.orchestrator import DriftOrchestrator, RunReport


def register_entity_with_model(
    orchestrator: DriftOrchestrator,
    entity_key: str,
    train_features_df: pd.DataFrame,
    model: Any = None,
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
    train_logs: Optional[List[str]] = None,
    *,
    model_version: str | None = None,
    baseline_id: str | None = None,
) -> None:
    orchestrator.register_entity(
        entity_key,
        train_features_df=train_features_df,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        train_logs=train_logs,
        model_version=model_version,
        baseline_id=baseline_id,
    )
    all_features = (numeric_features or []) + (categorical_features or [])
    if model and all_features:
        X = train_features_df[all_features].to_numpy()
        feat_importance = get_feature_importance_from_model(model, X, all_features)
        # Store feature importance on the entity if nonempty
        if feat_importance:
            entity = orchestrator.get_entity(entity_key)
            setattr(entity, "feature_importance", feat_importance)


def enrich_run_report_with_impact(
    report: RunReport,
    entity: Any,
) -> None:
    # Requires entity to have psi results and optional feature_importance
    drift_scores: Dict[str, float] = {}
    for psi_res in getattr(report, "psi", []):
        drift_scores[psi_res.feature] = psi_res.psi_score
    feature_importance: Dict[str, float] = {}
    if hasattr(entity, "feature_importance"):
        feature_importance = getattr(entity, "feature_importance")
    if drift_scores and feature_importance:
        ranked = compute_feature_impact_ranking(drift_scores, feature_importance)
        report.ranked_impact = ranked
        # Also attach the ranking to any relevant alert's extra
        for alert in getattr(report, "alerts", []):
            if hasattr(alert, "extra") and isinstance(alert.extra, dict):
                alert.extra["ranked_impact"] = ranked
    else:
        # If not enough info to rank, ensure field exists & is empty
        report.ranked_impact = []
