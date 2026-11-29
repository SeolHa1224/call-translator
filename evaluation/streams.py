"""문장들을 대화처럼 틈을 두고 이어 붙여 긴 스트림 만들기."""
from typing import Iterator

import numpy as np

from evaluation.reazon import Utt

# (확률, (최소초, 최대초)) — 0.4초 미만은 VAD 침묵 기준(0.5초)보다 짧은 빠른 주고받기
GAP_BUCKETS = [(0.3, (0.1, 0.4)), (0.5, (0.4, 1.0)), (0.2, (1.0, 2.0))]


def pick_blocks(n_total: int, n_blocks: int = 10, block_len: int = 30, seed: int = 0) -> list[range]:
    """겹치지 않는 연속 구간 n_blocks개. tiny는 파일 이름(해시)순이라 이어진 문장도 서로 다른 방송·화자다."""
    free = n_total - n_blocks * block_len
    if free < 0:
        raise ValueError(f"문장 {n_total}개로는 {n_blocks}×{block_len} 묶음을 못 만듦")
    offsets = np.sort(np.random.default_rng(seed).integers(0, free + 1, n_blocks))
    return [range(int(o) + i * block_len, int(o) + (i + 1) * block_len) for i, o in enumerate(offsets)]


def draw_gap(rng: np.random.Generator) -> float:
    i = rng.choice(len(GAP_BUCKETS), p=[p for p, _ in GAP_BUCKETS])
    lo, hi = GAP_BUCKETS[i][1]
    return float(rng.uniform(lo, hi))


def build_stream(utts: list[Utt], rng: np.random.Generator, sr: int = 16000) -> tuple[np.ndarray, str]:
    parts = [np.zeros(int(0.5 * sr), np.float32)]
    for u in utts:
        parts += [u.audio.astype(np.float32), np.zeros(int(draw_gap(rng) * sr), np.float32)]
    return np.concatenate(parts), "".join(u.text for u in utts)


def chunked(audio: np.ndarray, sr: int = 16000, block_s: float = 0.1) -> Iterator[np.ndarray]:
    n = int(sr * block_s)
    return (audio[i:i + n] for i in range(0, len(audio), n))
