"""번역: 키가 있으면 DeepL API Free, 없으면 내 PC에서 도는 로컬 모델(CTranslate2, 앱은 CPU에서 돌린다)."""
import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

import deepl

# 키 없을 때 쓰는 모델: NLLB-600M을 큰 번역 모델의 번역으로 추가 학습한 것(docs/decisions.md 13번). 해시로 고정
LOCAL_MODEL = ("https://github.com/SeolHa1224/call-translator/releases/download/model-nllb-600m-ja-ko-distill-v4/"
               "nllb-600m-ja-ko-distill-v4.zip#sha256=fb2963c7f61fbff83ee1e21f60c804d4cde175d2f8f56318d1e6cf78709f9a8d")
MAX_NEW_TOKENS = 96  # 끝 토큰을 안 내고 계속 생성해도 지연이 이 길이에서 묶이게
# 말투는 원문을 따른다: 반말로 고정하면 존댓말 원문까지 반말이 된다(평가에서 확인, translation_results_casual_prompt.md)
SYSTEM = ("You translate Japanese game voice chat into natural Korean. Keep the speaker's politeness level: "
          "casual Japanese becomes casual Korean (반말), polite Japanese becomes polite Korean (존댓말). "
          "Output only the Korean translation of the last message, nothing else.")
_QUOTES = [('"', '"'), ("'", "'"), ("「", "」"), ("『", "』")]


class Translator:
    def __init__(self, api_key: str):
        self._t = deepl.DeepLClient(api_key, max_retries=1, timeout_s=3)  # deepl 2.x: Translator → DeepLClient

    def translate(self, text: str, source: str, target: str, context: str = "") -> str:
        extra = {}
        if context:
            extra["context"] = context  # 앞 대화: 번역되지 않고 애매한 표현 고르는 데만 참고됨 (글자 수 과금 없음)
        return self._t.translate_text(text, source_lang=source.upper(), target_lang=target.upper(), **extra).text


def build_chat_prompt(text: str, context: str, no_think: bool) -> str:
    user = f"Earlier messages (context only, do not translate):\n{context}\n\nTranslate:\n{text}" if context else text
    prompt = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
              f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
    return prompt + ("<think>\n\n</think>\n\n" if no_think else "")  # Qwen3 생각 모드 끄기


def clean_output(raw: str) -> str:
    """작은 LLM이 붙이는 설명 줄·따옴표를 걷어낸다."""
    line = next((l for l in raw.strip().splitlines() if l.strip()), "").strip()
    for a, b in _QUOTES:
        if len(line) >= 2 and line.startswith(a) and line.endswith(b):
            line = line[1:-1]
            break
    return line.strip()


class ModelFileError(RuntimeError):
    pass


def model_cache_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "call-translator" / "models" if base else Path.home() / ".call-translator" / "models"


def fetch_zip(url: str, sha256: str, cache_dir: Path) -> Path:
    """zip 모델을 받아 해시를 확인하고 푼다. 이미 풀려 있으면 받지 않는다."""
    zip_name = unquote(Path(urlparse(url).path).name)
    target = cache_dir / Path(zip_name).stem
    if target.exists():
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    part = cache_dir / (zip_name + ".part")  # 끊긴 다운로드를 완성본으로 착각하지 않게 — 매번 처음부터 받는다
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != sha256.lower():
        part.unlink()
        raise ModelFileError(f"모델 파일이 손상됨 (해시 불일치): {zip_name}")
    tmp = cache_dir / (target.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        with zipfile.ZipFile(part) as z:
            for m in z.namelist():
                if not (tmp / m).resolve().is_relative_to(tmp.resolve()):  # 경로 탈출 막기
                    raise ModelFileError(f"모델 파일이 손상됨 (잘못된 경로): {m}")
            z.extractall(tmp)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        part.unlink(missing_ok=True)
        raise
    tmp.replace(target)
    part.unlink()
    return target


class LocalTranslator:
    """일본어→한국어 전용. 모델은 첫 실행 때 받는다(공개 주소, 토큰 불필요)."""

    def __init__(self, model: str, device: str = "cuda", compute_type: str = "int8_float16"):
        self._setup(model)
        self._load(device, compute_type)

    def _setup(self, model: str):
        """모델 출처 세 가지: "저장소@커밋"(Hugging Face), 로컬 폴더(절대 경로), "https://…/x.zip#sha256=…"."""
        if "://" in model:
            url, _, frag = model.partition("#")
            self._source = ("zip", url, frag.removeprefix("sha256="))
            name = Path(urlparse(url).path).stem
        elif Path(model).is_absolute():
            self._source = ("dir", Path(model))
            name = Path(model).name
        else:
            repo, _, rev = model.partition("@")  # "저장소@커밋"이면 그 커밋으로 고정
            self._source = ("hub", repo, rev or None)
            name = repo.split("/")[-1]
        self.label = f"로컬({name})"
        self._kind = "nllb" if "nllb" in name.lower() else "chatml"
        self._no_think = "Qwen3" in name and "Instruct-2507" not in name  # 2507 Instruct는 생각 모드가 없음

    def _resolve(self) -> Path:
        kind, *rest = self._source
        if kind == "dir":
            return rest[0]
        if kind == "zip":
            return fetch_zip(rest[0], rest[1], model_cache_dir())
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(rest[0], revision=rest[1]))

    def _load(self, device: str, compute_type: str):
        import ctranslate2  # 무거운 import는 여기서만: `import app`이 GPU 라이브러리를 부르지 않게
        from tokenizers import Tokenizer

        from asr import _add_cuda_dlls
        _add_cuda_dlls()  # Whisper보다 먼저 올려도 cublas64_12.dll을 찾게
        path = self._resolve()
        self._tok = Tokenizer.from_file(f"{path}/tokenizer.json")
        cls = ctranslate2.Translator if self._kind == "nllb" else ctranslate2.Generator
        self._gen = cls(str(path), device=device, compute_type=compute_type)

    def translate(self, text: str, source: str, target: str, context: str = "") -> str:
        if (source, target) != ("ja", "ko"):
            raise ValueError(f"로컬 번역은 ja→ko만 지원합니다: {source}→{target}")
        if self._kind == "nllb":  # 맥락은 쓰지 않는다(문장 번역 모델)
            src = ["jpn_Jpan", *self._tok.encode(text, add_special_tokens=False).tokens, "</s>"]
            hyp = self._gen.translate_batch([src], target_prefix=[["kor_Hang"]], beam_size=4,
                                            max_decoding_length=MAX_NEW_TOKENS)[0].hypotheses[0][1:]
            return self._tok.decode([self._tok.token_to_id(t) for t in hyp]).strip()
        tokens = self._tok.encode(build_chat_prompt(text, context, self._no_think), add_special_tokens=False).tokens
        res = self._gen.generate_batch([tokens], max_length=MAX_NEW_TOKENS, sampling_topk=1,
                                       include_prompt_in_result=False, end_token=["<|im_end|>", "<|endoftext|>"])
        return clean_output(self._tok.decode(res[0].sequences_ids[0]))
