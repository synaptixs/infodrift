from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from drift_monitor.monitoring.orchestrator import DriftOrchestrator
from drift_monitor.monitoring.entity import register_entity_with_model, enrich_run_report_with_impact

class DummyTreeModel:
    def __init__(self, importances):
        self.feature_importances_ = np.array(importances)

class DummyLinearModel:
    def __init__(self, coefs):
        self.coef_ = np.array(coefs)

def test_ranking_absent_without_model() -> None:
    df = pd.DataFrame({
        'a': np.random.normal(size=100),
        'b': np.random.normal(size=100)
    })
    orchestrator = DriftOrchestrator()
    orchestrator.register_entity('foo', df, numeric_features=['a', 'b'])
    run_df = pd.DataFrame({'a': np.random.normal(size=30), 'b': np.random.normal(size=30)})
    alerts = orchestrator.run('foo', prod_features_df=run_df)
    report = orchestrator.latest_report('foo')
    assert report is not None
    assert hasattr(report, 'ranked_impact'), 'RunReport must have ranked_impact field'
    assert report.ranked_impact == [], 'ranked_impact stays empty without model info'
    # No ranked impact in alert extra fields
    for alert in report.alerts:
        if hasattr(alert, 'extra') and isinstance(alert.extra, dict):
            assert 'ranked_impact' not in alert.extra

def test_ranking_feature_with_model_tree() -> None:
    np.random.seed(0)
    # Feature X drifts, is much more important than Y
    X = np.random.normal(size=100)
    Y = np.random.normal(loc=0, size=100)
    df = pd.DataFrame({'x': X, 'y': Y})
    model = DummyTreeModel(importances=[0.8, 0.2])
    orchestrator = DriftOrchestrator()
    register_entity_with_model(
        orchestrator,
        'ent1',
        train_features_df=df,
        model=model,
        numeric_features=['x', 'y'],
    )
    # Drift x heavily in production, y stays the same
    prod = pd.DataFrame({'x': np.random.normal(loc=5, size=100), 'y': np.random.normal(loc=0, size=100)})
    orchestrator.run('ent1', prod_features_df=prod)
    report = orchestrator.latest_report('ent1')
    assert report is not None
    ranked = report.ranked_impact
    assert ranked, 'produces a ranked impact list when model is given'
    # x has highest impact score as it drifts and is important
    assert ranked[0]['feature'] == 'x', f"Expected 'x' first, got {ranked[0]['feature']}"
    # Each item has the necessary fields
    for item in ranked:
        for field in ('feature', 'drift_score', 'importance', 'impact_score'):
            assert field in item
    # Alerts get ranked_impact in extra
    for alert in report.alerts:
        if hasattr(alert, 'extra') and isinstance(alert.extra, dict):
            assert 'ranked_impact' in alert.extra
            assert isinstance(alert.extra['ranked_impact'], list)


def test_works_for_sklearn_linear_model() -> None:
    from sklearn.linear_model import LogisticRegression
    np.random.seed(42)
    X = np.random.normal(size=(120, 2))
    y = (X[:,0] > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    df = pd.DataFrame({"f1": X[:,0], "f2": X[:,1]})
    orchestrator = DriftOrchestrator()
    register_entity_with_model(
        orchestrator,
        'entL',
        train_features_df=df,
        model=model,
        numeric_features=['f1', 'f2']
    )
    prod = pd.DataFrame({"f1": np.random.normal(loc=10, size=60), "f2": np.random.normal(size=60)})
    orchestrator.run('entL', prod_features_df=prod)
    report = orchestrator.latest_report('entL')
    assert report is not None
    ranked = report.ranked_impact
    assert len(ranked) > 0
    # Most important feature is f1 (used to generate y and is drifted)
    assert ranked[0]['feature'] == 'f1', f"Expected 'f1' first, got {ranked[0]['feature']}"


def test_shap_optional_dependency(monkeypatch) -> None:
    # monkeypatch importlib to simulate missing shap
    import drift_monitor.feature_impact
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    class Dummy:
        def __init__(self):
            self.feature_importances_ = np.array([1.0, 0.0])
    orchestrator = DriftOrchestrator()
    df = pd.DataFrame({"a": np.random.normal(size=50), "b": np.random.normal(size=50)})
    register_entity_with_model(
        orchestrator,
        'entS',
        train_features_df=df,
        model=Dummy(),
        numeric_features=['a', 'b']
    )
    prod = pd.DataFrame({"a": np.random.normal(loc=100, size=50), "b": np.random.normal(size=50)})
    orchestrator.run('entS', prod_features_df=prod)
    report = orchestrator.latest_report('entS')
    assert report is not None
    assert report.ranked_impact, 'Ranking still available even if SHAP is not importable'
