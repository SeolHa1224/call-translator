import json
import wave

import numpy as np

from asr import Transcript
from debuglog import log_utterance
from pipeline import Line


def test_saves_wav_and_jsonl_row(tmp_path):
    audio = np.zeros(16000 * 2, np.float32)
    t = Transcript("右から来てる", "ja", 0.9, 0.1)
    log_utterance(tmp_path, audio, t, Line("in", "右から来てる", "오른쪽에서 오고 있어"))
    log_utterance(tmp_path, audio, None, None)  # 인식 중 예외가 나도 기록은 남아야 함

    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["text"] == "右から来てる" and rows[0]["translation"] == "오른쪽에서 오고 있어"
    assert rows[0]["seconds"] == 2.0 and rows[0]["shown"] == "in"
    assert rows[1]["text"] is None and rows[1]["shown"] is None
    with wave.open(str(tmp_path / rows[0]["file"])) as w:
        assert w.getnframes() == 32000 and w.getframerate() == 16000
