import queue
import tkinter as tk

import pytest

from overlay import Overlay
from pipeline import Line

LONG = "そのかわいいポイントみたいなのが違うんかな結構男のロマンよみんなもすればいいじゃん靴下直せばいいじゃん" * 3


@pytest.fixture
def ov():
    root = tk.Tk()
    o = Overlay(root, queue.Queue())
    yield o
    root.destroy()


def _feed(o, n):
    for _ in range(n):
        o.lines.put(Line("in", LONG, LONG.replace("じゃん", "잖아")))
    o._poll()
    o.root.update()


def test_long_lines_stay_on_screen_and_bottom_fixed(ov):
    _feed(ov, 1)
    bottom = ov.root.winfo_y() + ov.root.winfo_height()
    _feed(ov, 6)
    r = ov.root
    assert r.winfo_y() >= 0
    assert r.winfo_y() + r.winfo_height() <= r.winfo_screenheight()
    assert abs(r.winfo_y() + r.winfo_height() - bottom) <= 2  # 아래 모서리는 그대로, 위로 자람
    assert r.winfo_height() <= r.winfo_screenheight() // 2


def test_newest_line_kept_when_too_tall(ov):
    _feed(ov, 6)
    ov.lines.put(Line("in", "最新", "최신"))
    ov._poll()
    assert ov.history[-1].original == "最新"


def test_window_near_top_does_not_go_above_screen(ov):
    ov.bottom = 300  # 사용자가 창을 화면 위쪽으로 옮겨둔 경우
    _feed(ov, 6)
    assert ov.root.winfo_y() >= 0
    assert ov.root.winfo_y() + ov.root.winfo_height() <= ov.root.winfo_screenheight()
