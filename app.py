"""실시간 통화 번역기 실행: python app.py"""
import json
import os
import queue
import threading
import time
from collections import deque
import tkinter as tk
from pathlib import Path

DEFAULTS = {"deepl_api_key": "", "output_device": None, "edit_key": "f9",
            "listen_lang": "ja", "my_lang": "ko", "whisper_model": "large-v3", "debug_log": False}


def load_config(path="config.json") -> dict:
    cfg = dict(DEFAULTS)
    p = Path(path)
    if p.exists():
        cfg.update(json.loads(p.read_text(encoding="utf-8-sig")))
    cfg["deepl_api_key"] = os.environ.get("DEEPL_API_KEY") or cfg["deepl_api_key"]
    if not cfg["deepl_api_key"]:
        raise SystemExit("DEEPL_API_KEY 환경변수나 config.json에 DeepL 키를 넣어주세요")
    return cfg


def main():
    import keyboard

    from asr import Recognizer
    from debuglog import log_utterance
    from audio import loopback_chunks, prefetch, split_speech
    from overlay import Overlay
    from pipeline import Line, handle_incoming, safe_call
    from translate import Translator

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
            state["tr"] = Translator(cfg["deepl_api_key"])
            state["rec"] = Recognizer(cfg["whisper_model"])
        except Exception as e:
            return put(Line("error", f"시작 실패: {e}"))
        threading.Thread(target=listen_forever, daemon=True).start()
        put(Line("in", f"준비됨 — {cfg['edit_key'].upper()}: 창 옮기기 모드"))

    root = tk.Tk()
    overlay = Overlay(root, lines)
    keyboard.add_hotkey(cfg["edit_key"], overlay.toggle_edit)
    put(Line("in", "음성 인식 모델 불러오는 중..."))
    threading.Thread(target=boot, daemon=True).start()
    root.mainloop()


if __name__ == "__main__":
    main()
