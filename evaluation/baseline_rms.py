"""앱에서 지운 옛 자르기(소리 크기 RMS 기준). 평가 기준선 전용 — 원래 코드 그대로, 최대 길이만 실사용 때 값 4.0초."""
from typing import Iterable, Iterator

import numpy as np

from audio import MIN_UTTERANCE_S


def split_utterances(chunks: Iterable[np.ndarray], sample_rate: int = 16000, silence_rms: float = 0.01,
                     min_silence_s: float = 0.6, max_utterance_s: float = 4.0) -> Iterator[np.ndarray]:
    buf: list[np.ndarray] = []
    size = 0
    silent = 0  # 말하는 중 끝에 쌓인 무음 샘플 수

    def flush():
        nonlocal buf, size, silent
        audio = np.concatenate(buf)[:size - silent] if buf else np.zeros(0, np.float32)
        buf, size, silent = [], 0, 0
        return audio if len(audio) >= MIN_UTTERANCE_S * sample_rate else None

    for chunk in chunks:
        loud = len(chunk) and float(np.sqrt(np.mean(chunk ** 2))) >= silence_rms
        if loud:
            silent = 0
        elif not buf:
            continue
        else:
            silent += len(chunk)
        buf.append(chunk)
        size += len(chunk)
        if silent >= min_silence_s * sample_rate or size >= max_utterance_s * sample_rate:
            out = flush()
            if out is not None:
                yield out
    if buf:
        out = flush()
        if out is not None:
            yield out
