import numpy as np

from asr import Transcript
from evaluation.run_eval import CONFIGS, load_or_make_manifest, run_config

SR = 16000


class FakeRec:
    def __init__(self, *transcripts):
        self.ts = list(transcripts)

    def transcribe(self, audio, language):
        return self.ts.pop(0)


def ja(text):
    return Transcript(text, "ja", 0.9, 0.1)


def split_into(*seconds):
    return lambda chunks: (np.zeros(int(s * SR), np.float32) for s in seconds)


def test_run_config_counts_and_cer():
    rec = FakeRec(ja("あい"), Transcript("오른쪽", "ko", 0.9, 0.1), ja("う"))
    r = run_config([(np.zeros(SR * 10, np.float32), "あいう")], split_into(1, 1, 1), rec, max_s=4.0)
    assert r["segments"] == 3 and r["dropped"] == 1 and r["forced"] == 0
    assert r["cer"] == 0.0 and r["hyps"] == ["あいう"] and r["rtf"] > 0


def test_run_config_all_dropped_gives_cer_one():
    r = run_config([(np.zeros(SR, np.float32), "今日")], split_into(), FakeRec(), max_s=4.0)
    assert r["cer"] == 1.0 and r["segments"] == 0


def test_forced_cut_counted():
    r = run_config([(np.zeros(SR * 5, np.float32), "あ")], split_into(4.0, 1.0), FakeRec(ja("あ"), ja("")), max_s=4.0)
    assert r["forced"] == 1 and r["dropped"] == 1


def test_configs_match_spec():
    assert [(c.name, c.splitter, c.model, c.beam) for c in CONFIGS] == [
        ("출발점", "rms", "large-v3-turbo", 1), ("A", "rms", "large-v3-turbo", 5), ("B", "rms", "large-v3", 5),
        ("A8", "rms8", "large-v3-turbo", 5), ("C", "vad", "large-v3-turbo", 5), ("D", "vad", "large-v3", 5)]


def test_manifest_reused_not_resampled(tmp_path):
    names = [f"{i:04d}" for i in range(400)]
    p = tmp_path / "manifest.txt"
    first = load_or_make_manifest(p, names)
    assert len(first) == 10 and len(first[0]) == 30
    assert load_or_make_manifest(p, names) == first
    p.write_text("0001\n0002\n\n0003\n", encoding="utf-8")
    assert load_or_make_manifest(p, names) == [["0001", "0002"], ["0003"]]


def test_drop_reasons_split_noise_and_language():
    rec = FakeRec(Transcript("", "ja", 0.9, 1.0), Transcript("오른쪽", "ko", 0.9, 0.1), ja("あ"))
    r = run_config([(np.zeros(SR * 5, np.float32), "あ")], split_into(1, 1, 1), rec, max_s=8.0)
    assert r["dropped"] == 2 and r["dropped_noise"] == 1 and r["dropped_lang"] == 1


def test_main_exits_with_message_when_data_unavailable(monkeypatch):
    import pytest
    from evaluation import reazon, run_eval

    def deny(data_dir):
        raise reazon.DataAccessError("거부")
    monkeypatch.setattr(reazon, "read_index", deny)
    with pytest.raises(SystemExit, match="거부"):
        run_eval.main()
