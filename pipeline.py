"""음성 → 자막 한 줄(Line)."""
import re
from dataclasses import dataclass
from typing import Literal

from asr import Transcript, is_noise


@dataclass
class Line:
    kind: Literal["in", "error"]
    original: str
    translation: str = ""


def safe_call(fn, *args) -> Line | None:
    try:
        return fn(*args)
    except Exception as e:  # 인식 오류가 조용히 사라지지 않게
        return Line("error", f"오류: {e}")


def recognize(audio, recognizer, listen_lang="ja") -> Transcript | None:
    """앱과 평가가 같이 쓰는 인식+거르기. 잡음이거나 듣는 언어가 아니면 None."""
    t = recognizer.transcribe(audio, language=None)
    # 확률 컷은 두지 않는다: 짧은 일본어 콜은 감지 확률이 낮게 나온다
    if is_noise(t):
        return None
    if t.language != listen_lang:
        if not (listen_lang == "ja" and _looks_japanese(t.text)):
            return None
        # Whisper 언어 감지는 소리가 크면 일본어를 ko로 틀린다. 틀린 언어로 받아쓰면 large-v3는
        # "시청해주셔서 감사합니다" 같은 문장을 지어 붙이므로, 일본어로 지정해 다시 받아쓴다.
        t = recognizer.transcribe(audio, language=listen_lang)
        if is_noise(t):
            return None
    return t


# 한국어로 잘못 받아쓸 때 large-v3가 끝에 지어 붙이는 문구. 판정에서만 빼고, 실제 결과는 일본어로 다시 받아쓴다.
_KO_OUTRO = re.compile(r"시청\s*해\s*주셔서\s*감사합니다\.?|한글\s*자막.*$")


def _looks_japanese(text: str) -> bool:
    """가나가 있고, 가나+한자가 한글보다 많으면 일본어로 본다 (한국어 말 속 일본어 한 단어는 제외)."""
    text = _KO_OUTRO.sub("", text)
    kana = sum("\u3040" <= c <= "\u30ff" for c in text)
    kanji = sum("\u4e00" <= c <= "\u9fff" for c in text)
    hangul = sum("\uac00" <= c <= "\ud7a3" or "\u1100" <= c <= "\u11ff" or "\u3130" <= c <= "\u318f" for c in text)
    return kana > 0 and kana + kanji > hangul


def handle_incoming(audio, recognizer, translator, listen_lang="ja", my_lang="ko", context="") -> Line | None:
    t = recognize(audio, recognizer, listen_lang)
    if t is None:
        return None
    try:
        return Line("in", t.text, translator.translate(t.text, listen_lang, my_lang, context=context))
    except Exception as e:
        return Line("error", f"번역 실패: {e}")
