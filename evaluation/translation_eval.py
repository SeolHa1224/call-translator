"""키 없이 쓸 로컬 번역 모델 고르기: Tatoeba 일본어→한국어에서 chrF·시간·GPU 메모리를 DeepL과 비교한다.

실행: .venv\\Scripts\\python -m evaluation.translation_eval   (번역기 앱은 꺼 두기: GPU 메모리 측정이 섞인다)
"""
import datetime
import gc
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

from evaluation.metrics import chrf
from evaluation.tatoeba import Pair, load_pairs

HERE = Path(__file__).parent
CANDIDATES = [  # 작은 순, "저장소@커밋"(2026-11-30 측정한 판)
    ("Qwen3-0.6B", "jncraton/Qwen3-0.6B-ct2-int8@2c231d99a62d92312754253a8d1beff62dd502ec"),
    ("NLLB-600M", "JustFrederik/nllb-200-distilled-600M-ct2-int8@302d78f00e6fdb50a1064059df7c392b735e9d05"),
    ("Qwen3-1.7B", "jncraton/Qwen3-1.7B-ct2-int8@4d92852b8d2733fe891aabec779e1d9c8a2f419c"),
    ("NLLB-1.3B", "JustFrederik/nllb-200-1.3B-ct2-int8@1bc38c391686836b5f0e4a7baaecafd58659a881"),
    ("Qwen3-4B", "jncraton/Qwen3-4B-Instruct-2507-ct2-int8@ab26c167dd687295980bbfc9f6b696f455b794c4"),
]
LICENSE = {"Qwen3": "Apache 2.0", "NLLB": "CC BY-NC 4.0 (비상업)"}
MAX_CHRF_GAP, MAX_MEDIAN_S, MIN_FREE_MB = 3.0, 0.5, 500  # 스펙의 고르는 규칙


def pick_sample(pairs: list[Pair], n: int = 300, seed: int = 0) -> list[Pair]:
    pairs = sorted(pairs)
    return sorted(random.Random(seed).sample(pairs, min(n, len(pairs))))


def load_or_make_manifest(path: Path, pairs: list[Pair]) -> list[Pair]:
    """한 줄에 일본어 문장 ID 하나. 있으면 그대로 써서 다시 돌려도 같은 표본."""
    if not path.exists():
        path.write_text("\n".join(str(p.id) for p in pick_sample(pairs)) + "\n", encoding="utf-8")
    by_id = {p.id: p for p in pairs}
    return [by_id[int(x)] for x in path.read_text(encoding="utf-8").split()]


def measure(translator, sample: list[Pair]) -> dict:
    hyps, times = [], []
    for p in sample:
        start = time.perf_counter()
        hyps.append(translator.translate(p.ja, "ja", "ko"))
        times.append(time.perf_counter() - start)
    return {"chrf": chrf([p.ko for p in sample], hyps), "median_s": statistics.median(times), "hyps": hyps}


def measure_deepl(client, sample: list[Pair], cache: Path, batch: int = 50) -> dict:
    """DeepL은 한 문장씩 300번 부르면 429(요청 과다)로 막힌다: 50문장씩 묶어 보내고, 결과를 저장해 다시 돌릴 때 한도를 아낀다."""
    ids = [p.id for p in sample]
    saved = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if saved.get("ids") == ids:
        hyps, per_s = saved["hyps"], saved["per_sentence_s"]
    else:
        hyps, start = [], time.perf_counter()
        for i in range(0, len(sample), batch):
            hyps += [r.text for r in client.translate_text([p.ja for p in sample[i:i + batch]],
                                                           source_lang="JA", target_lang="KO")]
        per_s = (time.perf_counter() - start) / len(sample)  # 묶음 시간 / 문장 수 — 앱의 한 문장 왕복 시간과는 다름
        cache.write_text(json.dumps({"ids": ids, "hyps": hyps, "per_sentence_s": per_s}, ensure_ascii=False),
                         encoding="utf-8")
    return {"chrf": chrf([p.ko for p in sample], hyps), "median_s": per_s, "hyps": hyps}


def choose(rows: list[dict], deepl_chrf: float) -> str | None:
    """메모리·속도 조건을 지키는 것 중 작은 순으로 DeepL과 3점 이내인 첫 후보, 없으면 그중 chrF 최고."""
    ok = [r for r in rows if "error" not in r and r["median_s"] <= MAX_MEDIAN_S and r["free_mb"] >= MIN_FREE_MB]
    close = [r for r in ok if deepl_chrf - r["chrf"] <= MAX_CHRF_GAP]
    if close:
        return close[0]["name"]
    return max(ok, key=lambda r: r["chrf"])["name"] if ok else None


def make_blind(sample: list[Pair], a_hyps: list[str], b_hyps: list[str], n: int = 20, seed: int = 0):
    """이름을 가린 나란히 비교. key[i] == "a"면 i번 문장의 1)이 a 쪽."""
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(sample)), min(n, len(sample))))
    blocks, key = ["# 번역 비교 — 문장마다 더 자연스러운 쪽(1 또는 2)"], []
    for k, i in enumerate(idx, 1):
        first = rng.choice("ab")
        x, y = (a_hyps[i], b_hyps[i]) if first == "a" else (b_hyps[i], a_hyps[i])
        blocks.append(f"### {k}. {sample[i].ja}\n1) {x}\n2) {y}")
        key.append(first)
    return "\n\n".join(blocks) + "\n", key


def _deepl_key() -> str:
    """앱과 같은 곳(환경변수 → config.json)에서 읽는다. 키는 출력하지 않는다."""
    if os.environ.get("DEEPL_API_KEY"):
        return os.environ["DEEPL_API_KEY"]
    cfg = HERE.parent / "config.json"
    return json.loads(cfg.read_text(encoding="utf-8-sig")).get("deepl_api_key", "") if cfg.exists() else ""


def _gpu_mb() -> tuple[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10).stdout.split("\n")[0]
    used, total = (int(x) for x in out.split(","))
    return used, total


def _gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _write_results(rows: list[dict], deepl: dict | None, chosen: str | None, n: int):
    (HERE / "translation_results.json").write_text(
        json.dumps({"deepl": deepl and {k: v for k, v in deepl.items() if k != "hyps"},
                    "candidates": [{k: v for k, v in r.items() if k != "hyps"} for r in rows], "chosen": chosen},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    base = deepl["chrf"] if deepl else None
    md = ["| 후보 | 저장소 | 라이선스 | chrF | DeepL과 차이 | 문장당 시간(중앙값) | 늘어난 GPU 메모리 | 남은 GPU 메모리 |",
          "|---|---|---|---|---|---|---|---|"]
    if deepl:
        md.append(f"| DeepL (기준) | API | — | {base:.1f} | — | (50문장 묶음, 참고 안 함) | — | — |")
    for r in rows:
        if "error" in r:
            md.append(f"| {r['name']} | `{r['repo']}` | {r['license']} | 실패: {r['error']} | | | | |")
            continue
        gap = f"{r['chrf'] - base:+.1f}" if base is not None else "—"
        md.append(f"| {r['name']} | `{r['repo']}` | {r['license']} | {r['chrf']:.1f} | {gap} | {r['median_s']:.2f}초 "
                  f"| {r['added_mb']} MB | {r['free_mb']} MB |")
    md += ["", f"고른 모델: **{chosen or '없음 (조건을 지키는 후보가 없음)'}**",
           f"규칙: Whisper large-v3와 함께 올린 상태에서 남은 메모리 ≥ {MIN_FREE_MB} MB, 문장당 ≤ {MAX_MEDIAN_S}초, "
           f"그중 작은 순으로 DeepL과 chrF 차이 ≤ {MAX_CHRF_GAP:g}점인 첫 후보(없으면 chrF 최고).",
           "", f"Tatoeba 일본어→한국어 {n}문장 (CC BY 2.0 FR). GPU: {_gpu_name()}, 측정일 {datetime.date.today()}.",
           "", "알려진 한계:",
           "- Tatoeba 문장은 서로 독립이라 앱의 맥락(직전 3문장) 효과는 재지 않는다.",
           "- 정답 번역이 하나뿐이라 맞는 다른 표현도 감점된다.",
           "- 시간은 Whisper를 올려 둔 상태에서 번역만 잰 값이다(DeepL은 네트워크 왕복 포함)."]
    (HERE / "translation_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    from asr import Recognizer
    import deepl

    from translate import LocalTranslator

    sample = load_or_make_manifest(HERE / "translation_manifest.txt", load_pairs(HERE / "data" / "tatoeba"))
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    print(f"문장 {len(sample)}개")

    base = None
    if key := _deepl_key():
        base = measure_deepl(deepl.DeepLClient(key, max_retries=5), sample, out / "deepl.json")  # 429면 라이브러리가 기다렸다 재시도
        print(f"DeepL: chrF {base['chrf']:.1f}", flush=True)
    else:
        print("DeepL 기준선 없음 (키 없음)")

    rec = Recognizer("large-v3")  # 실제 앱처럼 Whisper를 올려 둔 상태에서 잰다
    rows = []
    for name, repo in CANDIDATES:
        row = {"name": name, "repo": repo, "license": LICENSE[name.split("-")[0]]}
        before, total = _gpu_mb()
        try:
            tr = LocalTranslator(repo)
            tr.translate("こんにちは", "ja", "ko")  # 첫 호출의 준비 시간이 섞이지 않게
            r = measure(tr, sample)
        except Exception as e:  # 저장소 문제·메모리 부족이면 그 후보만 빠진다
            row["error"] = f"{type(e).__name__}: {e}"[:120]
            print(f"{name}: 실패 {row['error']}", flush=True)
        else:
            used, _ = _gpu_mb()
            row.update(chrf=r["chrf"], median_s=r["median_s"], added_mb=used - before, free_mb=total - used, hyps=r["hyps"])
            (out / f"translation_{name}.txt").write_text(
                "\n\n".join(f"원문: {p.ja}\n정답: {p.ko}\n번역: {h}" for p, h in zip(sample, r["hyps"])), encoding="utf-8")
            print(f"{name}: chrF {r['chrf']:.1f}, {r['median_s']:.2f}초, +{row['added_mb']}MB, 남음 {row['free_mb']}MB",
                  flush=True)
        rows.append(row)
        tr = None
        gc.collect()
    del rec

    chosen = choose(rows, base["chrf"]) if base else None
    _write_results(rows, base, chosen, len(sample))
    if chosen and base:
        hyps = next(r["hyps"] for r in rows if r["name"] == chosen)
        md, key = make_blind(sample, hyps, base["hyps"])
        (out / "blind.md").write_text(md, encoding="utf-8")
        (out / "blind_key.json").write_text(json.dumps({"a": chosen, "b": "DeepL", "key": key}), encoding="utf-8")
    print(f"결과: {HERE / 'translation_results.md'}")


if __name__ == "__main__":
    main()
