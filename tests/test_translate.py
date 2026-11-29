from types import SimpleNamespace

from translate import Translator


def test_upper_codes_and_no_network_on_create():
    tr = Translator("fake-key")  # 네트워크 없이 생성돼야 함 (deepl 2.x API)
    calls = []
    tr._t.translate_text = lambda text, **kw: calls.append((text, kw)) or SimpleNamespace(text="ok")
    assert tr.translate("右", "ja", "ko") == "ok"
    assert calls[0][1] == {"source_lang": "JA", "target_lang": "KO"}

def test_context_forwarded_only_when_given():
    tr = Translator("fake-key")
    calls = []
    tr._t.translate_text = lambda text, **kw: calls.append(kw) or SimpleNamespace(text="ok")
    tr.translate("右", "ja", "ko", context="敵が来た")
    tr.translate("右", "ja", "ko", context="")
    assert calls[0]["context"] == "敵が来た"
    assert "context" not in calls[1]
