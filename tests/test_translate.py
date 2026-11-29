from types import SimpleNamespace

import pytest

from translate import MAX_NEW_TOKENS, LocalTranslator, Translator, build_chat_prompt, clean_output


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



class _FakeTok:
    """글자 하나 = 토큰 하나. id는 처음 본 순서대로."""
    def __init__(self):
        self.vocab = []

    def token_to_id(self, t):
        if t not in self.vocab:
            self.vocab.append(t)
        return self.vocab.index(t)

    def encode(self, s, add_special_tokens=True):
        return SimpleNamespace(tokens=list(s), ids=[self.token_to_id(c) for c in s])

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)


class _FakeGen:
    def __init__(self, tok, output="", output_tokens=()):
        self.tok, self.output, self.output_tokens = tok, output, list(output_tokens)

    def generate_batch(self, prompts, **kw):
        self.source, self.kwargs = prompts, kw
        return [SimpleNamespace(sequences_ids=[self.tok.encode(self.output).ids])]

    def translate_batch(self, source, **kw):
        self.source, self.kwargs = source, kw
        return [SimpleNamespace(hypotheses=[self.output_tokens])]


def _fake(kind, **out):
    tr = LocalTranslator.__new__(LocalTranslator)  # 다운로드·모델 로딩 없이
    tr._kind, tr._no_think, tr._tok = kind, False, _FakeTok()
    tr._gen = _FakeGen(tr._tok, **out)
    return tr


def test_prompt_has_system_context_and_empty_think():
    p = build_chat_prompt("右だ", "敵が来た", no_think=True)
    assert p.startswith("<|im_start|>system\n")
    assert "敵が来た" in p and "右だ" in p
    assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_prompt_without_context_or_think():
    p = build_chat_prompt("右だ", "", no_think=False)
    assert "敵が来た" not in p and p.endswith("<|im_start|>assistant\n")


def test_cleanup_takes_first_line_and_strips_quotes():
    assert clean_output("「오른쪽이야」\n(설명: migi는 오른쪽)") == "오른쪽이야"
    assert clean_output('"오른쪽이야"  ') == "오른쪽이야"


def test_short_input_returns_translation():
    assert _fake("chatml", output="나이스").translate("ナイス", "ja", "ko") == "나이스"


def test_generation_is_capped():
    tr = _fake("chatml", output="x")
    tr.translate("右", "ja", "ko")
    assert tr._gen.kwargs["max_length"] == MAX_NEW_TOKENS
    assert tr._gen.kwargs["include_prompt_in_result"] is False


def test_nllb_uses_language_codes():
    tr = _fake("nllb", output_tokens=["kor_Hang", "오", "른", "쪽"])
    assert tr.translate("右", "ja", "ko") == "오른쪽"
    assert tr._gen.source[0][0] == "jpn_Jpan" and tr._gen.source[0][-1] == "</s>"
    assert tr._gen.kwargs["target_prefix"] == [["kor_Hang"]]


def test_other_languages_rejected():
    with pytest.raises(ValueError):
        _fake("chatml", output="x").translate("hello", "en", "ko")


def test_label_and_kind_from_repo_name():
    tr = LocalTranslator.__new__(LocalTranslator)
    tr._setup("jncraton/Qwen3-1.7B-ct2-int8")
    assert tr.label == "로컬(Qwen3-1.7B-ct2-int8)" and tr._kind == "chatml" and tr._no_think
    tr._setup("jncraton/Qwen3-4B-Instruct-2507-ct2-int8")
    assert not tr._no_think
    tr._setup("JustFrederik/nllb-200-1.3B-ct2-int8")
    assert tr._kind == "nllb"


def test_load_registers_cuda_dlls_first(monkeypatch):
    # Whisper보다 먼저 만들어도 cublas64_12.dll을 찾아야 한다(앱의 boot()는 번역기를 먼저 만든다)
    import huggingface_hub
    calls = []
    monkeypatch.setattr("asr._add_cuda_dlls", lambda: calls.append("dll"))

    def stop(repo, revision=None):
        calls.append("download")
        raise OSError("stop")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", stop)
    tr = LocalTranslator.__new__(LocalTranslator)
    tr._setup("JustFrederik/nllb-200-distilled-600M-ct2-int8")
    with pytest.raises(OSError):
        tr._load("cuda", "int8_float16")
    assert calls == ["dll", "download"]


def test_model_revision_is_pinned(monkeypatch):
    # 남의 변환본이라 저장소가 바뀌면 키 없는 사용자 모두의 번역이 조용히 달라진다 — 평가한 판으로 고정
    import huggingface_hub
    seen = {}

    def stop(repo, revision=None):
        seen.update(repo=repo, revision=revision)
        raise OSError("stop")
    monkeypatch.setattr("asr._add_cuda_dlls", lambda: None)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", stop)
    tr = LocalTranslator.__new__(LocalTranslator)
    tr._setup("JustFrederik/nllb-200-distilled-600M-ct2-int8@302d78f")
    assert tr.label == "로컬(nllb-200-distilled-600M-ct2-int8)"
    with pytest.raises(OSError):
        tr._load("cuda", "int8_float16")
    assert seen == {"repo": "JustFrederik/nllb-200-distilled-600M-ct2-int8", "revision": "302d78f"}


def test_default_model_is_pinned():
    from translate import LOCAL_MODEL
    assert "@" in LOCAL_MODEL
