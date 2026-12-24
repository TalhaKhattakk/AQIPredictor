from types import SimpleNamespace

import pytest

from agentweather import store


@pytest.mark.parametrize("groups", [[], [SimpleNamespace(version=1, commit_details=lambda limit: {})]])
def test_a_table_without_data_counts_as_missing(monkeypatch, groups):
    feature_store = SimpleNamespace(get_feature_groups=lambda name: groups)
    project = SimpleNamespace(get_feature_store=lambda: feature_store)
    monkeypatch.setattr(store, "_project", lambda: project)
    assert store.load("forecast_ledger", missing_ok=True) is None
