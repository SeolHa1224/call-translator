"""로컬 faster-whisper 음성 인식."""
import os
import site
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 무음/잡음에서 Whisper가 지어내는 유튜브 엔딩 문구들
_HALLUCINATIONS = ("ご視聴ありがとうございました", "チャンネル登録", "字幕作成", "Thank you for watching")


@dataclass
class Transcript:
    text: str
    language: str
    language_prob: float
    no_speech_prob: float


def is_noise(t: Transcript) -> bool:
    text = t.text.strip()
    return not text or t.no_speech_prob > 0.6 or any(h in text for h in _HALLUCINATIONS)


def _add_cuda_dlls():
    # pip로 받은 cuBLAS/cuDNN DLL을 Windows가 찾을 수 있게 등록
    for sp in site.getsitepackages():
        for bin_dir in Path(sp).glob("nvidia/*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]


class Recognizer:
    def __init__(self, model: str = "large-v3", beam_size: int = 5):
        _add_cuda_dlls()
        self.beam_size = beam_size
        from faster_whisper import WhisperModel
        self._model = WhisperModel(model, device="cuda", compute_type="int8_float16")

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        segments, info = self._model.transcribe(
            # beam 5 + large-v3: 실제 통화 녹음 비교에서 turbo/beam1보다 확실히 정확했음 (구간당 ~0.6초)
            audio, language=language, beam_size=self.beam_size, vad_filter=True, condition_on_previous_text=False)
        segments = list(segments)
        return Transcript(
            text="".join(s.text for s in segments).strip(),
            language=info.language,
            language_prob=info.language_probability,
            no_speech_prob=min((s.no_speech_prob for s in segments), default=1.0),
        )
