"""소리 받기(루프백·마이크)와 발화 단위로 자르기."""
import queue
import threading
from typing import Iterable, Iterator

import numpy as np

MIN_UTTERANCE_S = 0.3


def silero_spans(audio: np.ndarray) -> list[tuple[int, int]]:
    """사람 목소리 구간(샘플 단위). 소리 크기가 아니라 말소리인지로 판단해서 게임 소리가 계속돼도 끊는다."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(min_silence_duration_ms=500, speech_pad_ms=100)
    return [(s["start"], s["end"]) for s in get_speech_timestamps(audio, opts)]


def split_speech(chunks: Iterable[np.ndarray], sample_rate: int = 16000, vad=None, min_silence_s: float = 0.5,
                 max_utterance_s: float = 8.0, check_every_s: float = 0.3) -> Iterator[np.ndarray]:
    vad = vad or silero_spans
    sr = sample_rate
    buf = np.zeros(0, np.float32)
    pending = 0
    for chunk in chunks:
        buf = np.concatenate([buf, chunk])
        pending += len(chunk)
        if pending < check_every_s * sr:
            continue
        pending = 0
        while True:
            spans = vad(buf)
            if not spans:
                buf = buf[-int(0.3 * sr):]  # 말이 없으면 버퍼가 끝없이 커지지 않게 버림
                break
            s, e = spans[0]
            if e - s >= max_utterance_s * sr:  # 쉬지 않고 계속 말함 → 강제로 자름
                cut = s + int(max_utterance_s * sr)
                yield buf[s:cut]
                buf = buf[cut:]
                continue
            if len(buf) - e >= min_silence_s * sr:  # 말이 끝나고 충분히 조용함 → 내보냄
                if e - s >= MIN_UTTERANCE_S * sr:
                    yield buf[s:e]
                buf = buf[e:]
                continue
            buf = buf[max(0, s - int(0.2 * sr)):]  # 아직 말하는 중: 말 시작 전 앞부분만 정리
            break
    for s, e in vad(buf) if len(buf) else []:
        if e - s >= MIN_UTTERANCE_S * sr:
            yield buf[s:e]


def prefetch(it: Iterable, maxsize: int = 100) -> Iterator:
    """별도 스레드가 it를 쉬지 않고 읽어 큐에 쌓는다. 소비자가 느려도 소리 장치 버퍼가 넘치지 않게."""
    q: queue.Queue = queue.Queue(maxsize)
    done = object()

    def run():
        try:
            for x in it:
                q.put(x)
        except BaseException as e:
            q.put(e)
            return
        q.put(done)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not done:
        if isinstance(x, BaseException):
            raise x
        yield x


def _mono(data: np.ndarray) -> np.ndarray:
    return (data.mean(axis=1) if data.ndim == 2 else data).astype(np.float32)


def _find_speaker(device_name: str | None):
    import soundcard as sc
    if device_name is None:
        return sc.default_speaker()
    for sp in sc.all_speakers():
        if device_name.lower() in sp.name.lower():
            return sp
    raise RuntimeError(f"출력 장치를 찾을 수 없음: {device_name}")


def loopback_chunks(device_name: str | None, sample_rate: int = 16000, block_s: float = 0.1) -> Iterator[np.ndarray]:
    import soundcard as sc
    speaker = _find_speaker(device_name)
    mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
    with mic.recorder(samplerate=sample_rate, channels=1) as rec:
        while True:
            yield _mono(rec.record(numframes=int(sample_rate * block_s)))
