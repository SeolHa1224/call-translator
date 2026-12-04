from types import SimpleNamespace

import pytest

import app


def test_key_uses_deepl(monkeypatch):
    monkeypatch.setattr(app, "Translator", lambda key: ("deepl", key))
    tr, label = app.make_translator({"deepl_api_key": "k", "listen_lang": "ja", "my_lang": "ko"})
    assert tr == ("deepl", "k") and label == "DeepL"


def test_no_key_uses_local(monkeypatch):
    monkeypatch.setattr(app, "LocalTranslator", lambda repo: SimpleNamespace(label=f"로컬({repo})"))
    tr, label = app.make_translator({"deepl_api_key": "", "listen_lang": "ja", "my_lang": "ko"})
    assert label.startswith("로컬(")


def test_no_key_other_langs_refused():
    with pytest.raises(RuntimeError, match="DeepL 키"):
        app.make_translator({"deepl_api_key": "", "listen_lang": "en", "my_lang": "ko"})


def test_download_failure_becomes_error(monkeypatch):
    def boom(repo):
        raise OSError("offline")
    monkeypatch.setattr(app, "LocalTranslator", boom)
    with pytest.raises(OSError):  # boot()의 기존 try/except가 "시작 실패: …" 줄로 바꾼다
        app.make_translator({"deepl_api_key": "", "listen_lang": "ja", "my_lang": "ko"})


def test_import_app_stays_light():
    import sys
    assert "ctranslate2" not in sys.modules or "faster_whisper" in sys.modules
