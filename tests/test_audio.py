import numpy as np


SR = 16000


def tone(s):
    return (0.1 * np.sin(np.arange(int(SR * s)) / 5)).astype(np.float32)


def silence(s):
    return np.zeros(int(SR * s), np.float32)


def chunked(a, s=0.1):
    n = int(SR * s)
    return [a[i:i + n] for i in range(0, len(a), n)]






def test_prefetch_keeps_reading_while_consumer_is_slow():
    import time
    from audio import prefetch
    pulls = []

    def source():
        for i in range(5):
            pulls.append(time.monotonic())
            yield i

    got = []
    for x in prefetch(source()):
        got.append(x)
        time.sleep(0.2)  # 느린 인식·번역 흉내
    assert got == [0, 1, 2, 3, 4]
    assert pulls[-1] - pulls[0] < 0.1  # 소비자를 기다리지 않고 계속 읽어야 함


def test_prefetch_reraises_source_error():
    import pytest
    from audio import prefetch

    def source():
        yield 1
        raise RuntimeError("device unplugged")

    with pytest.raises(RuntimeError, match="device unplugged"):
        list(prefetch(source()))


def fake_vad(audio):
    """0.1초 창 RMS가 큰 곳을 '말'로 보는 결정적 가짜 VAD (0.5초 무음이면 구간 분리)."""
    n = SR // 10
    loud = [float(np.sqrt(np.mean(audio[i:i + n] ** 2))) > 0.01 for i in range(0, len(audio), n)]
    spans, start, quiet = [], None, 0
    for k, v in enumerate(loud):
        if v:
            start = k if start is None else start
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet >= 5:
                spans.append((start * n, (k - quiet + 1) * n))
                start, quiet = None, 0
    if start is not None:
        spans.append((start * n, (len(loud) - quiet) * n))
    return spans


def test_speech_split_by_pause():
    from audio import split_speech
    audio = np.concatenate([silence(0.5), tone(1), silence(1), tone(1.5), silence(1)])
    out = list(split_speech(chunked(audio), vad=fake_vad))
    assert [round(len(u) / SR, 1) for u in out] == [1.0, 1.5]


def test_speech_long_talk_force_cut():
    from audio import split_speech
    out = list(split_speech(chunked(tone(20)), vad=fake_vad, max_utterance_s=8.0))
    assert len(out) >= 2 and all(len(u) <= SR * 8 for u in out)
    assert sum(len(u) for u in out) >= SR * 19  # 자르면서 말을 버리면 안 됨


def test_speech_none_in_noise_only():
    from audio import split_speech
    assert list(split_speech(chunked(silence(5)), vad=fake_vad)) == []


def test_speech_trailing_utterance_flushed_at_end():
    from audio import split_speech
    out = list(split_speech(chunked(np.concatenate([silence(0.3), tone(1)])), vad=fake_vad))
    assert [round(len(u) / SR, 1) for u in out] == [1.0]
