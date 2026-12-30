"""Increment 178: the teaching page about the way from the hand to the cortex."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_nerve_page as b  # noqa: E402


def test_the_left_side_works_with_the_right_half_of_the_brain():
    d = b.data()
    for k, w in d["ways"].items():
        body = [p for piece in w["pieces"] for p in piece if p[1] < 1.4]
        assert max(p[0] for p in body) > .05 and min(p[0] for p in body) >= 0, k
        cortex = w["pieces"][-1][-1] if k.startswith("feel") else w["pieces"][0][0]
        assert cortex[0] < 0 and cortex[1] > 1.65, k
        for one, two in zip(w["pieces"], w["pieces"][1:]):          # no gap between the pieces of the way
            assert np.linalg.norm(np.subtract(one[-1], two[0])) < .035, k
        assert w["times"] == sorted(w["times"], key=lambda t: t or 0)


def test_every_nerve_has_a_card_and_runs_inside_the_body():
    from nerve_atlas import COURSE, TEXT

    assert set(COURSE) == set(TEXT) and len(COURSE) == 24
    for k, (lines, _, _) in COURSE.items():
        pts = np.array([p for line in lines for p in line])
        assert (b.body(pts) < 0.006).all(), k
    assert all(len(t) == 8 and all(t) for t in TEXT.values())


def test_the_page_is_one_file_and_says_what_it_is(tmp_path):
    b.main(tmp_path / "a.html")
    s = (tmp_path / "a.html").read_text(encoding="utf-8")
    assert "/*DATA*/null" not in s and "<script src" not in s and "fetch(" not in s
    for said in ("врач её ещё не проверял", "Для диагноза не годится", "<b>не определяет</b>", "отдельно по источникам не сверены", "Поражение самого нерва её не меняет", "Прочитана только выдержка"):
        assert said in s
