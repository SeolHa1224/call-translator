"""Tatoeba 일본어–한국어 문장 쌍 받기·읽기.

라이선스: CC BY 2.0 FR (tatoeba.org). 원문은 재배포하지 않고 문장 ID만 커밋한다.
"""
import bz2
import shutil
import urllib.request
from pathlib import Path
from typing import NamedTuple

URLS = {
    "jpn-kor_links.tsv.bz2": "https://downloads.tatoeba.org/exports/per_language/jpn/jpn-kor_links.tsv.bz2",
    "jpn_sentences.tsv.bz2": "https://downloads.tatoeba.org/exports/per_language/jpn/jpn_sentences.tsv.bz2",
    "kor_sentences.tsv.bz2": "https://downloads.tatoeba.org/exports/per_language/kor/kor_sentences.tsv.bz2",
}  # 합계 약 3.6MB
MIN_JA_CHARS = 3  # 너무 짧으면 한 글자에 점수가 크게 흔들린다


class Pair(NamedTuple):
    id: int  # 일본어 문장 ID
    ja: str
    ko: str


def download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        dest = data_dir / name
        if dest.exists():
            continue
        part = dest.with_suffix(dest.suffix + ".part")  # 중간에 끊겨도 반쪽 파일을 완성본으로 착각하지 않게
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.replace(dest)


def _rows(path: Path):
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line.rstrip("\n").split("\t")


def load_pairs(data_dir: Path) -> list[Pair]:
    """일본어 ID 오름차순. 한국어 번역이 여럿이면 ID가 가장 작은 것 하나만."""
    if not all((data_dir / n).exists() for n in URLS):
        download(data_dir)
    ja = {int(r[0]): r[2] for r in _rows(data_dir / "jpn_sentences.tsv.bz2")}
    ko = {int(r[0]): r[2] for r in _rows(data_dir / "kor_sentences.tsv.bz2")}
    best: dict[int, int] = {}
    for j, k in ((int(a), int(b)) for a, b in _rows(data_dir / "jpn-kor_links.tsv.bz2")):
        if j in ja and k in ko and len("".join(ja[j].split())) >= MIN_JA_CHARS:
            best[j] = min(k, best.get(j, k))
    return [Pair(j, ja[j], ko[k]) for j, k in sorted(best.items())]


def all_japanese(data_dir: Path) -> list[str]:
    """Tatoeba 일본어 문장 전부(한국어 번역이 없는 것 포함) — 학습 데이터에서 평가 누설을 막는 데 쓴다."""
    if not (data_dir / "jpn_sentences.tsv.bz2").exists():
        download(data_dir)
    return [r[2] for r in _rows(data_dir / "jpn_sentences.tsv.bz2")]
