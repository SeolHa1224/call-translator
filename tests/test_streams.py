import numpy as np

from evaluation.reazon import Utt
from evaluation.streams import build_stream, chunked, draw_gap, pick_blocks


def test_pick_blocks_disjoint_contiguous_deterministic():
    b = pick_blocks(1000)
    assert len(b) == 10 and all(len(r) == 30 for r in b)
    assert all(b[i].stop <= b[i + 1].start for i in range(9))
    assert b[-1].stop <= 1000
    assert b == pick_blocks(1000)


def test_draw_gap_bucket_ratios():
    rng = np.random.default_rng(1)
    g = np.array([draw_gap(rng) for _ in range(5000)])
    assert 0.1 <= g.min() and g.max() <= 2.0
    assert abs((g < 0.4).mean() - 0.3) < 0.03 and abs((g >= 1.0).mean() - 0.2) < 0.03


def test_build_stream_concats_audio_and_text():
    u = [Utt("a", np.ones(16000, np.float32), "あ"), Utt("b", np.ones(8000, np.float32), "い")]
    audio, ref = build_stream(u, np.random.default_rng(0))
    assert ref == "あい" and audio.sum() == 24000 and len(audio) > 24000 + 0.5 * 16000
    assert audio.dtype == np.float32


def test_chunked_sizes():
    assert [len(c) for c in chunked(np.zeros(2500, np.float32))] == [1600, 900]
