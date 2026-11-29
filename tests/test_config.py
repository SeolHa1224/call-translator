import json

import pytest

from app import load_config


def test_missing_file_gives_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPL_API_KEY", "k")
    c = load_config(tmp_path / "none.json")
    assert c["edit_key"] == "f9" and c["listen_lang"] == "ja" and c["deepl_api_key"] == "k"


def test_file_overrides_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPL_API_KEY", raising=False)
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"edit_key": "f7", "deepl_api_key": "x"}))
    c = load_config(p)
    assert c["edit_key"] == "f7" and c["listen_lang"] == "ja"


def test_missing_key_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPL_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="DEEPL_API_KEY"):
        load_config(tmp_path / "none.json")
