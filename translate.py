"""DeepL API Free 번역."""
import deepl


class Translator:
    def __init__(self, api_key: str):
        self._t = deepl.DeepLClient(api_key, max_retries=1, timeout_s=3)  # deepl 2.x: Translator → DeepLClient

    def translate(self, text: str, source: str, target: str, context: str = "") -> str:
        extra = {}
        if context:
            extra["context"] = context  # 앞 대화: 번역되지 않고 애매한 표현 고르는 데만 참고됨 (글자 수 과금 없음)
        return self._t.translate_text(text, source_lang=source.upper(), target_lang=target.upper(), **extra).text
