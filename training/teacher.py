"""큰 번역 모델(Seed-X-PPO-7B, OpenMDW)로 일본어→한국어 번역을 만든다 (학습용 venv에서 실행).

학습할 때만 쓰는 '선생' 모델이라 앱의 GPU 메모리와는 상관없다. llama.cpp 서버(Q6_K, 약 6GB)로 돌린다:
- transformers bf16은 8GB에 다 안 들어가 RAM으로 넘쳐 문장당 1.3초 (300문장 chrF 36.0).
- bitsandbytes 4비트(nf4)는 짧은 구어체(「知らない。」 등)에서 "< < <" 같은 쓰레기를 낸다.
- llama.cpp의 토크나이저는 이 모델 문장을 잘못 쪼갠다("late▁", "the▁"…; 300문장 chrF 32.0).
  그래서 원래 tokenizer.json으로 직접 토큰 ID를 만들어 보낸다.

준비 (한 번):
  python llama.cpp/convert_hf_to_gguf.py <Seed-X 폴더> --outtype bf16 --outfile seedx-bf16.gguf
  llama-quantize seedx-bf16.gguf seedx-q6k.gguf Q6_K
  llama-server -m seedx-q6k.gguf -ngl 99 -np 32 -c 8192 --port 8765   (PATH에 CUDA 12 DLL 폴더)
실행 예:
  python training/teacher.py --eval                                   # 평가 300문장 점수
  python training/teacher.py --gen IN.jsonl OUT.jsonl --limit 40000   # 학습 데이터 정답을 선생 번역으로
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.metrics import chrf  # noqa: E402

TEACHER = ("ByteDance-Seed/Seed-X-PPO-7B", "6ef78fc034ec86c0036d7a7ca2bfc24607f48050")
PROMPT = "Translate the following Japanese sentence into Korean:\n{} <ko>"  # 끝의 언어 태그는 필수(모델 설명서)
URL = "http://127.0.0.1:8765/completion"


@cache
def _tok():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    return Tokenizer.from_file(hf_hub_download(TEACHER[0], "tokenizer.json", revision=TEACHER[1]))


def translate_one(text: str, url: str = URL) -> str:
    ids = _tok().encode(PROMPT.format(text)).ids  # 맨 앞 <s> 포함
    body = json.dumps({"prompt": ids, "n_predict": 96, "temperature": 0, "cache_prompt": False})
    req = urllib.request.Request(url, body.encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["content"].strip()


CHAT_SYSTEM = ("You are a professional Japanese-to-Korean translator. Translate the user's Japanese text into natural "
               "Korean. Keep the speaker's politeness level: casual Japanese becomes casual Korean (반말), polite "
               "Japanese becomes polite Korean (존댓말). Output only the Korean translation.")


def translate_chat_one(text: str, url: str = URL) -> str:
    """일반 대화 모델(Qwen3.6, Gemma 4 등)용: 서버의 채팅 템플릿을 쓰고 생각 모드는 끈다."""
    body = json.dumps({"messages": [{"role": "system", "content": CHAT_SYSTEM}, {"role": "user", "content": text}],
                       "max_tokens": 96, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    req = urllib.request.Request(url.replace("/completion", "/v1/chat/completions"), body.encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def translate(texts: list[str], workers: int = 32, chat: bool = False) -> list[str]:
    with ThreadPoolExecutor(workers) as ex:  # 서버 슬롯 수만큼 동시에 보내야 GPU가 묶어서 처리한다
        return list(ex.map(translate_chat_one if chat else translate_one, texts))


def usable(ko: str) -> bool:
    """선생이 망가진 출력(태그 반복, 한글 없음)을 낸 쌍은 학습에서 뺀다."""
    return "<" not in ko and any("가" <= c <= "힣" for c in ko)


_POLITE = re.compile(r"(요|니다|세요|십시오|죠|까요|나요|습니까)[.?!…~\s\"]*$")


def polite(ko: str) -> bool:
    """문장 끝이 존댓말인지. 선생은 반말 자막도 존댓말로 바꾸는 버릇이 있어(자막 30% → 선생 64%) 그런 쌍을 뺀다."""
    return bool(_POLITE.search(ko.strip()))


_POLITE_JA = re.compile(r"(です|ます|ました|でした|ません|ください|でしょう|ございます|ましょう|ませんか)[かよね。！？!?…」\s]*$")


def polite_ja(ja: str) -> bool:
    """일본어 문장 끝이 정중체(です/ます)인지. 선생 번역의 말투가 원문과 맞는 쌍만 학습에 쓴다."""
    return bool(_POLITE_JA.search(ja.strip()))


def generate(src: Path, dst: Path, limit: int, chunk: int = 512, chat: bool = False, workers: int = 32) -> None:
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()][:limit]
    done = sum(1 for _ in dst.open(encoding="utf-8")) if dst.exists() else 0  # 끊겨도 이어서
    start = time.perf_counter()
    with dst.open("a", encoding="utf-8") as f:
        for i in range(done, len(rows), chunk):
            part = rows[i:i + chunk]
            for r, ko in zip(part, translate([r["ja"] for r in part], workers, chat)):
                f.write(json.dumps({"ja": r["ja"], "ko": ko, "ko_orig": r["ko"]}, ensure_ascii=False) + "\n")
            f.flush()
            n = i + len(part) - done
            print(f"{i + len(part):,}/{len(rows):,}  {(time.perf_counter() - start) / n:.3f}초/문장", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true", help="Tatoeba 평가 300문장으로 점수만 잰다")
    ap.add_argument("--gen", nargs=2, type=Path, metavar=("IN", "OUT"))
    ap.add_argument("--limit", type=int, default=40000)
    ap.add_argument("--chat", action="store_true", help="일반 대화 모델(채팅 템플릿)로 번역")
    ap.add_argument("--name", default="SeedX-q6k", help="평가 결과 파일·출력에 붙일 이름")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args(argv)
    if args.gen:
        generate(*args.gen, args.limit, chat=args.chat, workers=args.workers)
    if args.eval:
        from evaluation.tatoeba import load_pairs
        from evaluation.translation_eval import load_or_make_manifest
        ev = ROOT / "evaluation"
        sample = load_or_make_manifest(ev / "translation_manifest.txt", load_pairs(ev / "data" / "tatoeba"))
        start = time.perf_counter()
        hyps = translate([p.ja for p in sample], args.workers, args.chat)
        per_s = (time.perf_counter() - start) / len(sample)
        print(f"{args.name}: chrF {chrf([p.ko for p in sample], hyps):.1f}, 문장당 {per_s:.3f}초({args.workers}개 동시), "
              f"망가진 출력 {sum(not usable(h) for h in hyps)}개, 존댓말 {sum(map(polite, hyps))}개")
        (ev / "out" / f"translation_{args.name}.txt").write_text(
            "\n\n".join(f"원문: {p.ja}\n정답: {p.ko}\n번역: {h}" for p, h in zip(sample, hyps)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
