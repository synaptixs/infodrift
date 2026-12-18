"""Feature impact ranking by drift score and importance, including model SHAP if available."""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence

import importlib
import operator

import numpy as np


def get_feature_importance_from_model(model: Any, X: np.ndarray, feature_names: Sequence[str]) -> dict[str, float]:
    # Try model.feature_importances_ (tree-based/sklearn API)
    if hasattr(model, "feature_importances_"):
        importances = getattr(model, "feature_importances_")
        if len(importances) == len(feature_names):
            return {fn: float(val) for fn, val in zip(feature_names, importances)}
    # Try coef_ (linear/sklearn API)
    if hasattr(model, "coef_"):
        coefs = getattr(model, "coef_")
        # For multiclass, coefs can be 2D (n_classes, n_features); take max(abs) across classes.
        if len(coefs.shape) == 2:
            values = np.max(np.abs(coefs), axis=0)
        else:
            values = np.abs(coefs)
        if len(values) == len(feature_names):
            return {fn: float(val) for fn, val in zip(feature_names, values)}
    # Optionally: try SHAP if present
    try:
        import importlib.util
        shap_spec = importlib.util.find_spec("shap")
    except (ImportError, AttributeError):
        shap_spec = None
    if shap_spec is not None:
        import shap  # type: ignore
        explainer = shap.Explainer(model, X)
        shap_values = explainer(X)
        # .abs.mean(0): mean(|SHAP|) across samples for each feature
        importances = np.abs(shap_values.values).mean(axis=0)
        if importances.shape[0] == len(feature_names):
            return {fn: float(val) for fn, val in zip(feature_names, importances)}
    # Could not extract importances
    return {}


def compute_feature_impact_ranking(
    drift_scores: dict[str, float],
    feature_importance: dict[str, float],
    top_n: int = 10
) -> list[dict[str, float | str]]:
    # Compute impact score as (drift_score * importance)
    ranking: list[dict[str, float | str]] = []
    for feat in drift_scores:
        imp = float(feature_importance.get(feat, 0.0))
        impact_score = float(drift_scores[feat]) * imp
        ranking.append({
            'feature': feat,
            'drift_score': float(drift_scores[feat]),
            'importance': imp,
            'impact_score': impact_score,
        })
    # Sort descending by impact_score
    ranking.sort(key=operator.itemgetter('impact_score'), reverse=True)
    return ranking[:top_n]

