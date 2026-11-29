from asr import Transcript, is_noise
from pipeline import handle_incoming


class FakeRec:
    def __init__(self, t):
        self.t = t
        self.lang_arg = "unset"

    def transcribe(self, audio, language):
        self.lang_arg = language
        return self.t


class FakeTr:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []
        self.contexts = []

    def translate(self, text, source, target, context=""):
        if self.fail:
            raise RuntimeError("quota exceeded")
        self.calls.append((text, source, target))
        self.contexts.append(context)
        return f"<{text}>"


def T(text, lang="ja", p=0.9, ns=0.1):
    return Transcript(text, lang, p, ns)


def test_japanese_translated_to_korean():
    tr = FakeTr()
    line = handle_incoming(b"", FakeRec(T("右から来てる")), tr)
    assert line.kind == "in" and line.translation == "<右から来てる>"
    assert tr.calls == [("右から来てる", "ja", "ko")]


def test_korean_speaker_dropped_without_deepl_call():
    tr = FakeTr()
    assert handle_incoming(b"", FakeRec(T("오른쪽", lang="ko")), tr) is None
    assert tr.calls == []


def test_short_japanese_kept():
    assert handle_incoming(b"", FakeRec(T("ナイス", p=0.35)), FakeTr()) is not None


def test_hallucination_dropped():
    assert is_noise(T("ご視聴ありがとうございました"))
    assert is_noise(T("", ns=0.1))
    assert is_noise(T("右", ns=0.8))
    assert not is_noise(T("右"))


def test_listen_detects_language():
    rec = FakeRec(T("ナイス"))
    handle_incoming(b"", rec, FakeTr())
    assert rec.lang_arg is None

def test_translate_error_becomes_error_line():
    line = handle_incoming(b"", FakeRec(T("右")), FakeTr(fail=True))
    assert line.kind == "error" and "quota exceeded" in line.original


def test_safe_call_turns_crash_into_error_line():
    from pipeline import safe_call

    def boom():
        raise RuntimeError("CUDA out of memory")

    line = safe_call(boom)
    assert line.kind == "error" and "CUDA out of memory" in line.original
    assert safe_call(lambda: None) is None


def test_incoming_passes_recent_context():
    tr = FakeTr()
    handle_incoming(b"", FakeRec(T("右")), tr, context="敵が来た")
    assert tr.contexts == ["敵が来た"]


from pipeline import recognize


def test_recognize_keeps_japanese_and_asks_autodetect():
    rec = FakeRec(T("右から来てる"))
    assert recognize(b"", rec).text == "右から来てる"
    assert rec.lang_arg is None


def test_recognize_drops_other_language_and_noise():
    assert recognize(b"", FakeRec(T("오른쪽", lang="ko"))) is None
    assert recognize(b"", FakeRec(T("ご視聴ありがとうございました"))) is None


def test_recognize_keeps_japanese_text_even_if_detected_as_korean():
    # Whisper 언어 감지는 소리가 크면 일본어를 ko로 잘못 감지한다 — 받아쓴 글자는 일본어
    assert recognize(b"", FakeRec(T("国連の安全保障理事会では", lang="ko"))).text == "国連の安全保障理事会では"


def test_recognize_still_drops_korean_text():
    assert recognize(b"", FakeRec(T("또 어떤 가수가 있지", lang="ko"))) is None
    assert recognize(b"", FakeRec(T("Hi.", lang="en"))) is None


class SeqRec:
    def __init__(self, *ts):
        self.ts, self.langs = list(ts), []

    def transcribe(self, audio, language):
        self.langs.append(language)
        return self.ts.pop(0)


def test_misdetected_japanese_is_retranscribed_as_japanese():
    # large-v3가 ko로 잘못 감지하고 한국어 엔딩 문구를 지어 붙인 경우
    rec = SeqRec(T("国連の安全保障理事会では 시청해주셔서 감사합니다.", lang="ko"), T("国連の安全保障理事会では"))
    assert recognize(b"", rec).text == "国連の安全保障理事会では"
    assert rec.langs == [None, "ja"]


def test_korean_with_one_japanese_word_is_not_retranscribed():
    rec = SeqRec(T("오늘 진짜 すごい 했어 완전 대박이야", lang="ko"))
    assert recognize(b"", rec) is None and rec.langs == [None]


def test_correctly_detected_japanese_needs_one_pass():
    rec = SeqRec(T("右から来てる"))
    assert recognize(b"", rec).text == "右から来てる" and rec.langs == [None]


def test_short_japanese_call_with_korean_outro_is_retranscribed():
    rec = SeqRec(T("ナイス 시청해주셔서 감사합니다.", lang="ko"), T("ナイス"))
    assert recognize(b"", rec).text == "ナイス" and rec.langs == [None, "ja"]
    rec = SeqRec(T("右から来てる 한글자막 by 한효정", lang="ko"), T("右から来てる"))
    assert recognize(b"", rec).text == "右から来てる"
