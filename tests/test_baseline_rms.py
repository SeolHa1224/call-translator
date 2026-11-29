import numpy as np

from evaluation.baseline_rms import split_utterances

SR = 16000


def tone(s):
    return (0.1 * np.sin(np.arange(int(s * SR)) / 10)).astype(np.float32)


def silence(s):
    return np.zeros(int(s * SR), np.float32)


def chunked(a):
    return (a[i:i + SR // 10] for i in range(0, len(a), SR // 10))


def lengths(audio):
    return [round(len(u) / SR, 1) for u in split_utterances(chunked(audio))]


def test_two_utterances_split_on_silence():
    assert lengths(np.concatenate([tone(1), silence(1), tone(1), silence(1)])) == [1.0, 1.0]


def test_long_speech_force_cut_at_4s():
    assert lengths(tone(9)) == [4.0, 4.0, 1.0]


def test_silence_only_yields_nothing():
    assert lengths(silence(3)) == []
