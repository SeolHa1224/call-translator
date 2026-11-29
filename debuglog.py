"""진단용: 듣기 발화마다 녹음(wav) + 인식 결과 + 번역을 남긴다. config의 debug_log로 켬."""
import json
import wave
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np


def log_utterance(folder: Path, audio: np.ndarray, transcript, line, sample_rate: int = 16000) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".wav"
    with wave.open(str(folder / name), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    t = asdict(transcript) if transcript else {"text": None, "language": None, "language_prob": None, "no_speech_prob": None}
    row = {"file": name, "seconds": round(len(audio) / sample_rate, 2), **t,
           "shown": line.kind if line else None, "translation": line.translation if line else None}
    with open(folder / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
