"""긴 음성 스트림에 앱의 실제 자르기·인식 코드를 흘려 조건별 CER을 잰다.

실행: .venv\\Scripts\\python -m evaluation.run_eval
"""
import datetime
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from evaluation.metrics import cer
from evaluation.streams import build_stream, chunked, pick_blocks
from asr import is_noise
from pipeline import recognize

HERE = Path(__file__).parent
SPLIT_LABEL = {"rms": "RMS 최대 4초", "rms8": "RMS 최대 8초", "vad": "VAD 최대 8초"}
SR = 16000


class Config(NamedTuple):
    name: str
    splitter: str  # "rms" | "vad"
    model: str
    beam: int


CONFIGS = [
    Config("출발점", "rms", "large-v3-turbo", 1),  # 처음 실사용 설정
    Config("A", "rms", "large-v3-turbo", 5),
    Config("B", "rms", "large-v3", 5),
    Config("A8", "rms8", "large-v3-turbo", 5),  # 최대 길이만 VAD와 같은 8초로 — 자르기 방식과 최대 길이의 효과를 분리
    Config("C", "vad", "large-v3-turbo", 5),
    Config("D", "vad", "large-v3", 5),  # 현재 앱
]


def _splitters():
    from audio import split_speech
    from evaluation.baseline_rms import split_utterances
    return {"rms": (split_utterances, 4.0),
            "rms8": (lambda chunks: split_utterances(chunks, max_utterance_s=8.0), 8.0),
            "vad": (split_speech, 8.0)}


class _LastTranscript:
    """recognize()가 왜 버렸는지(잡음 vs 언어) 알 수 있게 마지막 인식 결과를 기억한다."""
    def __init__(self, rec):
        self.rec, self.last = rec, None

    def transcribe(self, audio, language):
        self.last = self.rec.transcribe(audio, language)
        return self.last


def run_config(streams: list[tuple[np.ndarray, str]], split, recognizer, max_s: float, sr: int = SR) -> dict:
    hyps, segments, forced, dropped, dropped_noise = [], 0, 0, 0, 0
    recognizer = _LastTranscript(recognizer)
    start = time.perf_counter()
    for audio, _ in streams:
        texts = []
        for seg in split(chunked(audio, sr)):
            segments += 1
            forced += len(seg) >= (max_s - 0.15) * sr
            t = recognize(seg, recognizer)
            if t is None:
                dropped += 1
                dropped_noise += is_noise(recognizer.last)
            else:
                texts.append(t.text)
        hyps.append("".join(texts))
    elapsed = time.perf_counter() - start
    total_s = sum(len(a) for a, _ in streams) / sr
    return {"cer": cer([r for _, r in streams], hyps), "segments": segments, "forced": int(forced),
            "dropped": dropped, "dropped_noise": int(dropped_noise), "dropped_lang": dropped - int(dropped_noise),
            "rtf": elapsed / total_s if total_s else 0.0, "hyps": hyps}


def load_or_make_manifest(path: Path, names: list[str]) -> list[list[str]]:
    """한 줄에 문장 이름 하나, 빈 줄로 묶음 구분. 있으면 그대로 써서 다시 돌려도 같은 표본."""
    if not path.exists():
        blocks = [[names[i] for i in r] for r in pick_blocks(len(names))]
        path.write_text("\n\n".join("\n".join(b) for b in blocks) + "\n", encoding="utf-8")
    text = path.read_text(encoding="utf-8").strip()
    return [b.split() for b in text.split("\n\n")]


def _gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _write_results(results: dict, n_streams: int, audio_s: float):
    rows = [{**c._asdict(), **{k: v for k, v in results[c.name].items() if k != "hyps"}} for c in CONFIGS]
    (HERE / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["| 조건 | 자르기 | 모델 | beam | CER | 조각 | 강제 잘림 | 버려짐 (잡음/언어) | RTF |",
          "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['name']} | {SPLIT_LABEL[r['splitter']]} | {r['model']} | {r['beam']} | {r['cer']:.1%} | {r['segments']} "
           f"| {r['forced']} | {r['dropped']} ({r['dropped_noise']}/{r['dropped_lang']}) | {r['rtf']:.3f} |" for r in rows]
    md += ["", f"ReazonSpeech tiny에서 연속 문장 묶음 {n_streams}개, 오디오 {audio_s / 60:.1f}분. "
               f"GPU: {_gpu_name()}, 측정일 {datetime.date.today()}.",
           "", "알려진 한계:",
           "- 표기 차이(分かる/わかる, 漢数字/숫자)도 오류로 센다.",
           "- TV 방송 음성이라 게임 보이스챗과 다르다.",
           "- 문장 사이 틈은 디지털 무음이라 실제 배경 소음보다 쉽다."]
    (HERE / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    from asr import Recognizer
    import urllib.error

    from evaluation import reazon

    data = HERE / "data"
    try:
        blocks = load_or_make_manifest(HERE / "manifest.txt", [n for n, _ in reazon.read_index(data)])
        by_name = {u.name: u for u in reazon.load_tiny(data, [n for b in blocks for n in b])}
    except reazon.DataAccessError as e:
        raise SystemExit(str(e))
    except urllib.error.URLError as e:
        raise SystemExit(f"ReazonSpeech 다운로드 실패(네트워크 확인): {e.reason}")
    rng = np.random.default_rng(0)
    streams = [build_stream([by_name[n] for n in b], rng) for b in blocks]
    audio_s = sum(len(a) for a, _ in streams) / SR
    print(f"스트림 {len(streams)}개, {audio_s / 60:.1f}분")

    splitters, results = _splitters(), {}
    (HERE / "out").mkdir(exist_ok=True)
    for model in dict.fromkeys(c.model for c in CONFIGS):  # 8GB VRAM: 모델은 한 번에 하나만
        rec = Recognizer(model)
        rec.transcribe(np.zeros(SR, np.float32), None)  # 첫 호출의 CUDA 준비 시간이 RTF에 섞이지 않게
        for c in (c for c in CONFIGS if c.model == model):
            rec.beam_size = c.beam
            split, max_s = splitters[c.splitter]
            r = results[c.name] = run_config(streams, split, rec, max_s)
            (HERE / "out" / f"{c.name}.txt").write_text(
                "\n\n".join(f"정답: {ref}\n인식: {h}" for (_, ref), h in zip(streams, r["hyps"])), encoding="utf-8")
            print(f"{c.name}: CER {r['cer']:.1%}, 조각 {r['segments']}, 강제 {r['forced']}, "
                  f"버려짐 {r['dropped']}, RTF {r['rtf']:.3f}", flush=True)
        del rec
        gc.collect()
    _write_results(results, len(streams), audio_s)
    print(f"결과: {HERE / 'results.md'}")


if __name__ == "__main__":
    main()
