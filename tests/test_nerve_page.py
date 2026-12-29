"""Increment 178: the teaching page about the way from the hand to the cortex."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_nerve_page as b  # noqa: E402


def test_the_signal_of_the_left_hand_goes_to_the_right_half():
    d = b.data()
    assert all(p[0] > 0 for p in d["nerves"]["median"]) and d["spot"]["right"][0] < 0 < d["spot"]["left"][0]


def test_nerves_run_inside_the_body():
    pts = np.array([p for line in b.NERVES.values() for p in line] + b.CORD)
    assert (b.body(pts) < 0.012).all(), [(tuple(p), round(float(x), 3)) for p, x in zip(pts, b.body(pts)) if x >= 0.012]


def test_the_page_is_one_file_and_says_what_it_is(tmp_path):
    b.main(tmp_path / "a.html")
    s = (tmp_path / "a.html").read_text(encoding="utf-8")
    assert "/*DATA*/null" not in s and "<script src" not in s and "fetch(" not in s
    for said in ("врач её ещё не проверял", "Для диагноза не годится", "<b>не определяет</b>", "Это пример, а не норма", "Прочитана только выдержка"):
        assert said in s
