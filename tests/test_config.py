from agentweather.config import Settings, missing_secrets


def test_spaces_and_line_breaks_around_keys_are_ignored(monkeypatch):
    monkeypatch.setenv("HOPSWORKS_API_KEY", "abc.def\r\n")
    assert Settings.secret("HOPSWORKS_API_KEY") == "abc.def"


def test_blank_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "  ")
    assert Settings.secret("GROQ_API_KEY", required=False) is None
    assert "GROQ_API_KEY" in missing_secrets()
