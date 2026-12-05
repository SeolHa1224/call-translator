"""실시간 통화 번역기 실행: python app.py"""
import json
import os
import queue
import threading
import time
from collections import deque
import tkinter as tk
from pathlib import Path

from translate import LOCAL_MODEL, LocalTranslator, Translator

DEFAULTS = {"deepl_api_key": "", "output_device": None, "edit_key": "f9",
            "listen_lang": "ja", "my_lang": "ko", "whisper_model": "large-v3", "debug_log": False}


def load_config(path="config.json") -> dict:
    cfg = dict(DEFAULTS)
    p = Path(path)
    if p.exists():
        cfg.update(json.loads(p.read_text(encoding="utf-8-sig")))
    cfg["deepl_api_key"] = os.environ.get("DEEPL_API_KEY") or cfg["deepl_api_key"]
    return cfg


def make_translator(cfg: dict):
    """키가 있으면 DeepL, 없으면 로컬 모델. (번역기, 자막 창에 띄울 이름)"""
    if cfg["deepl_api_key"]:
        return Translator(cfg["deepl_api_key"]), "DeepL"
    if (cfg["listen_lang"], cfg["my_lang"]) != ("ja", "ko"):  # 평가하지 않은 조합을 조용히 돌리지 않는다
        raise RuntimeError("이 언어 조합은 DeepL 키가 필요합니다 (config.json의 deepl_api_key)")
    # CPU에서: 게임에 GPU 메모리를 약 0.9GB 더 남긴다. 번역 결과는 같고 문장당 0.06 → 0.22초 (docs/decisions.md 14번)
    tr = LocalTranslator(LOCAL_MODEL, device="cpu", compute_type="int8")
    return tr, tr.label


def main():
    import keyboard

    from asr import Recognizer
    from debuglog import log_utterance
    from audio import loopback_chunks, prefetch, split_speech
    from overlay import Overlay
    from pipeline import Line, handle_incoming, safe_call

    cfg = load_config(Path(__file__).with_name("config.json"))
    langs = {"listen_lang": cfg["listen_lang"], "my_lang": cfg["my_lang"]}
    lines: "queue.Queue[Line]" = queue.Queue()
    state: dict = {}

    def put(line):
        if line is not None:
            lines.put(line)

    last = threading.local()  # 진단 기록용: 이 스레드가 마지막으로 받은 인식 결과

    class Recorded:  # 진단 기록용으로 인식 결과를 남겨두는 얇은 래퍼
        def transcribe(self, audio, language):
            last.t = state["rec"].transcribe(audio, language)
            return last.t

    rec = Recorded()

    def listen_forever():
        # shortcut: 시간과 무관하게 최근 3문장을 맥락으로 씀, 대화가 오래 끊긴 뒤 첫 문장엔 엉뚱한 맥락일 수 있음
        recent: deque[str] = deque(maxlen=3)
        while True:
            try:
                # 캡처는 prefetch 스레드가 쉬지 않고 하고(큐 무제한), 여기서는 말 구간 찾기·인식·번역
                for utt in split_speech(prefetch(loopback_chunks(cfg["output_device"]), maxsize=0)):
                    last.t = None
                    line = safe_call(handle_incoming, utt, rec, state["tr"], *langs.values(), " ".join(recent))
                    if line and line.kind == "in":
                        recent.append(line.original)
                    put(line)
                    if cfg["debug_log"]:
                        log_utterance(Path(__file__).with_name("debug"), utt, last.t, line)
            except Exception as e:  # 장치 분리 등 — 죽지 말고 재시작
                put(Line("error", f"듣기 오류, 3초 후 재시작: {e}"))
                time.sleep(3)

    def boot():
        try:
            if not cfg["deepl_api_key"]:
                put(Line("in", "번역 모델 준비 중 (처음 한 번은 받느라 몇 분 걸려요)..."))
            state["tr"], label = make_translator(cfg)
            state["rec"] = Recognizer(cfg["whisper_model"])
        except Exception as e:
            return put(Line("error", f"시작 실패: {e}"))
        threading.Thread(target=listen_forever, daemon=True).start()
        put(Line("in", f"준비됨 — 번역: {label} — {cfg['edit_key'].upper()}: 창 옮기기 모드"))

    root = tk.Tk()
    overlay = Overlay(root, lines)
    keyboard.add_hotkey(cfg["edit_key"], overlay.toggle_edit)
    put(Line("in", "음성 인식 모델 불러오는 중..."))
    threading.Thread(target=boot, daemon=True).start()
    root.mainloop()


if __name__ == "__main__":
    main()
