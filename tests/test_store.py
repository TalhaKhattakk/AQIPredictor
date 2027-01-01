import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from agentweather import store


@pytest.mark.parametrize("groups", [[], [SimpleNamespace(version=1, commit_details=lambda limit: {})]])
def test_a_table_without_data_counts_as_missing(monkeypatch, groups):
    feature_store = SimpleNamespace(get_feature_groups=lambda name: groups)
    project = SimpleNamespace(get_feature_store=lambda: feature_store)
    monkeypatch.setattr(store, "_project", lambda: project)
    assert store.load("forecast_ledger", missing_ok=True) is None


def test_saving_reads_only_the_newest_commits(monkeypatch):
    class DeltaTable:
        def history(self, limit=None):
            commits = [{"version": v, "operation": "MERGE", "timestamp": v} for v in range(200, 0, -1)]
            return commits[:limit]

    original, seen = DeltaTable.history, {}

    def insert(df, wait):
        seen["history"] = DeltaTable().history()
        seen["one"] = DeltaTable().history(1)

    monkeypatch.setitem(sys.modules, "deltalake", SimpleNamespace(DeltaTable=DeltaTable))
    monkeypatch.setattr(store, "_table", lambda name: SimpleNamespace(id=1, created="2026-12-22T07:30:00Z", insert=insert))
    store.save("alerts", pd.DataFrame({"time": [pd.Timestamp("2027-01-01", tz="UTC")]}))
    assert [c["version"] for c in seen["history"]] == [200, 199, 198, 197, 196, -1]
    assert seen["history"][-1]["timestamp"] == pd.Timestamp("2026-12-22T07:30:00Z").timestamp() * 1000
    assert len(seen["one"]) == 1 and DeltaTable.history is original
