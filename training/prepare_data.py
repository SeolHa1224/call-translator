"""OpenSubtitles 일본어–한국어 자막 쌍을 받아 거르고 학습/개발용으로 나눈다.

실행: .venv\\Scripts\\python -m training.prepare_data --out %USERPROFILE%/call-translator-train/data
출처: OPUS OpenSubtitles v2024 (P. Lison & J. Tiedemann, 2016). 원문은 커밋하지 않는다.
"""
import argparse
import io
import json
import random
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable

from evaluation.metrics import normalize
from evaluation.tatoeba import all_japanese

URL = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/moses/ja-ko.txt.zip"  # 약 32MB
ROOT = Path(__file__).resolve().parent.parent
_DASH = re.compile(r"(^|\s)[-‐–―]+\s*")  # 한 줄에 두 화자: "- 行こう - うん"
_SOUND = re.compile(r"[（(][^）)]*[）)]")  # 효과음 설명: （銃声）
_KANA_KANJI = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_HANGUL = re.compile(r"[\uac00-\ud7a3]")


def clean_line(s: str) -> str:
    s = _SOUND.sub(" ", s.replace("♪", " ").replace("♬", " "))
    s = _DASH.sub(" ", s)
    return " ".join(s.split())


def _scripts_ok(ja: str, ko: str) -> bool:
    return bool(_KANA_KANJI.search(ja)) and bool(_HANGUL.search(ko))


def _length_ok(ja: str, ko: str) -> bool:
    return 2 <= len(ja) <= 80 and 1 <= len(ko) <= 100 and 0.3 <= len(ko) / len(ja) <= 3.0  # 줄 맞춤이 틀린 쌍 거르기


def keep_pair(ja: str, ko: str) -> bool:
    return _scripts_ok(ja, ko) and _length_ok(ja, ko)


def leak_key(ja: str) -> str:
    """전각/반각·공백·문장부호만 다른 문장을 같은 문장으로 본다."""
    return normalize(ja)


def filter_pairs(pairs: Iterable[tuple[str, str]], blocked: set[str]) -> tuple[list[tuple[str, str]], dict[str, int]]:
    stats = {"raw": 0, "after_clean": 0, "after_script": 0, "after_length": 0, "after_dedup": 0, "after_leak": 0}
    seen, kept = set(), []
    for ja, ko in pairs:
        stats["raw"] += 1
        ja, ko = clean_line(ja), clean_line(ko)
        if not ja or not ko:
            continue
        stats["after_clean"] += 1
        if not _scripts_ok(ja, ko):
            continue
        stats["after_script"] += 1
        if not _length_ok(ja, ko):
            continue
        stats["after_length"] += 1
        if ja in seen:
            continue
        seen.add(ja)
        stats["after_dedup"] += 1
        if leak_key(ja) in blocked:  # 평가 문장(Tatoeba)이 학습에 섞이면 점수가 부풀어 의미가 없다
            continue
        stats["after_leak"] += 1
        kept.append((ja, ko))
    return kept, stats


def split(kept: list, n_dev: int = 2000, n_train: int = 300000, seed: int = 0) -> tuple[list, list]:
    shuffled = kept[:]
    random.Random(seed).shuffle(shuffled)
    return shuffled[n_dev:n_dev + n_train], shuffled[:n_dev]


def score_threshold(scores: list[float], keep: float) -> float:
    """점수(낮을수록 좋음) 중 가장 좋은 keep 비율이 통과하는 기준값."""
    ordered = sorted(scores)
    return ordered[max(1, round(len(ordered) * keep)) - 1]


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    part.replace(dest)


def _read_moses(zip_path: Path) -> Iterable[tuple[str, str]]:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        ja_name = next(n for n in names if n.endswith(".ja"))
        ko_name = next(n for n in names if n.endswith(".ko"))
        with z.open(ja_name) as fj, z.open(ko_name) as fk:
            yield from zip(io.TextIOWrapper(fj, encoding="utf-8"), io.TextIOWrapper(fk, encoding="utf-8"))


def _write_jsonl(path: Path, pairs: list[tuple[str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ja, ko in pairs:
            f.write(json.dumps({"ja": ja, "ko": ko}, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    zip_path = args.out / "OpenSubtitles-v2024-ja-ko.txt.zip"
    _download(URL, zip_path)
    blocked = {leak_key(s) for s in all_japanese(ROOT / "evaluation" / "data" / "tatoeba")}
    kept, stats = filter_pairs(_read_moses(zip_path), blocked)
    train, dev = split(kept)
    _write_jsonl(args.out / "train.jsonl", train)
    _write_jsonl(args.out / "dev.jsonl", dev)
    labels = {"raw": "원본 줄", "after_clean": "자막 기호 정리 후 빈 줄 제거", "after_script": "가나·한자 / 한글 있음",
              "after_length": "길이·비율 범위 안", "after_dedup": "같은 일본어 첫 쌍만", "after_leak": "Tatoeba와 같은 문장 제거"}
    md = ["# 파인튜닝 데이터 거르기 통계", "", "| 단계 | 남은 쌍 |", "|---|---|"]
    md += [f"| {labels[k]} | {v:,} |" for k, v in stats.items()]
    md += ["", f"학습 {len(train):,}쌍, 개발용 {len(dev):,}쌍 (시드 0). 누설 검사에 쓴 Tatoeba 일본어 문장 {len(blocked):,}개.",
           "", "출처: OPUS OpenSubtitles v2024 ja-ko (P. Lison and J. Tiedemann, 2016, OpenSubtitles2016). "
           "원문은 저장소에 넣지 않는다."]
    (ROOT / "evaluation" / "finetune_data_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
