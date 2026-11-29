"""항상 위, 클릭 통과 자막 창. 편집 모드에서만 창을 클릭해 옮길 수 있음."""
import ctypes
import queue
import threading
import tkinter as tk
from collections import deque

from pipeline import Line

GWL_EXSTYLE = -20
WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOPMOST = 0x80000, 0x20, 0x8
WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x80, 0x08000000
PASSIVE = WS_EX_TRANSPARENT | WS_EX_NOACTIVATE  # 편집 모드에서 빠지는 비트

BG, FG, DIM, ERR = "#111111", "#ffffff", "#aaaaaa", "#ff6b6b"
FONT = "Malgun Gothic"
WIDTH = 420


class Overlay:
    def __init__(self, root: tk.Tk, lines: "queue.Queue[Line]",
                 max_lines: int = 6, alpha: float = 0.8):
        self.root, self.lines = root, lines
        self.history: deque[Line] = deque(maxlen=max_lines)
        self.editing = False
        self._toggle_req = threading.Event()  # 다른 스레드는 tk를 직접 만지지 않고 이것만 세운다

        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", alpha)
        root.configure(bg=BG)
        self.body = tk.Frame(root, bg=BG)
        self.body.pack(fill="both", expand=True, padx=8, pady=6)
        root.bind("<ButtonPress-1>", self._drag_start)
        root.bind("<B1-Motion>", self._drag)

        root.update_idletasks()
        self.bottom = root.winfo_screenheight() - 60  # 아래 모서리 고정, 줄이 늘면 위로 자람 (작업표시줄 위)
        root.geometry(f"{WIDTH}x40+{root.winfo_screenwidth() - WIDTH - 20}+{self.bottom - 40}")
        root.update_idletasks()
        self.hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        self._set_style(WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TOPMOST | PASSIVE, 0)
        root.after(100, self._poll)

    def _set_style(self, add: int, remove: int):
        u = ctypes.windll.user32
        cur = u.GetWindowLongW(self.hwnd, GWL_EXSTYLE)
        u.SetWindowLongW(self.hwnd, GWL_EXSTYLE, (cur | add) & ~remove)

    def toggle_edit(self) -> None:
        self._toggle_req.set()

    def _apply_toggle(self):
        self.editing = not self.editing
        u = ctypes.windll.user32
        if self.editing:
            self._prev_fg = u.GetForegroundWindow()  # 편집 끝나면 돌려줄 게임 창
            self._set_style(0, PASSIVE)
        else:
            self._set_style(PASSIVE, 0)
            if getattr(self, "_prev_fg", None):
                u.SetForegroundWindow(self._prev_fg)

    def _drag_start(self, e):
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def _drag(self, e):
        if self.editing:
            y = e.y_root - self._dy
            self.root.geometry(f"+{e.x_root - self._dx}+{y}")
            self.bottom = y + self.root.winfo_height()

    def _poll(self):
        if self._toggle_req.is_set():
            self._toggle_req.clear()
            self._apply_toggle()
        changed = False
        while True:
            try:
                self.history.append(self.lines.get_nowait())
                changed = True
            except queue.Empty:
                break
        if changed:
            self._render()
        self.root.after(100, self._poll)

    def _label(self, text, size=12, color=FG, bold=False):
        tk.Label(self.body, text=text, font=(FONT, size, "bold" if bold else "normal"), fg=color, bg=BG,
                 anchor="w", justify="left", wraplength=WIDTH - 20).pack(fill="x")

    def _render(self):
        max_h = self.root.winfo_screenheight() // 2
        h = self._build()
        while h > max_h and len(self.history) > 1:  # 너무 길면 오래된 줄부터 버려 최신 줄이 보이게
            self.history.popleft()
            h = self._build()
        h = max(min(h, max_h), 40)  # shortcut: 한 줄이 화면 절반보다 길면 그 줄의 끝이 잘림, 실제로 보이면 줄 자체를 자르기
        x = self.root.winfo_x()
        y = min(max(self.bottom - h, 0), self.root.winfo_screenheight() - h)  # 위로 자라되 화면 위·아래 끝은 못 넘게
        self.root.geometry(f"{WIDTH}x{h}+{x}+{y}")

    def _build(self) -> int:
        for w in self.body.winfo_children():
            w.destroy()
        for ln in self.history:
            if ln.kind == "error":
                self._label(ln.original, 10, ERR)
            elif ln.kind == "in":
                self._label(f"🎧 {ln.original}", 10, DIM)
                if ln.translation:
                    self._label(f"→ {ln.translation}", 13)
        self.root.update_idletasks()
        return self.body.winfo_reqheight() + 12
