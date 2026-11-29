import urllib.error
import wave

import numpy as np
import pytest

from evaluation import reazon


def _wav(path, seconds):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes((np.ones(int(16000 * seconds)) * 1000).astype("<i2").tobytes())


def test_forbidden_becomes_friendly(monkeypatch, tmp_path):
    def deny(url, *a, **k):
        raise urllib.error.HTTPError(url, 403, "Forbidden", None, None)
    monkeypatch.setattr(reazon.urllib.request, "urlopen", deny)
    with pytest.raises(reazon.DataAccessError, match="약관"):
        reazon.download_tiny(tmp_path)


def test_index_sorted_and_load_only_requested(tmp_path):
    (tmp_path / "tiny.tsv").write_text("000/b.wav\tいい\n000/a.wav\tああ\n", encoding="utf-8")
    _wav(tmp_path / "audio" / "000" / "a.wav", 0.5)
    _wav(tmp_path / "audio" / "000" / "b.wav", 0.25)
    assert reazon.read_index(tmp_path) == [("000/a.wav", "ああ"), ("000/b.wav", "いい")]
    [u] = reazon.load_tiny(tmp_path, ["000/b.wav"])
    assert u.name == "000/b.wav" and u.text == "いい"
    assert u.audio.dtype == np.float32 and abs(len(u.audio) - 4000) < 200
