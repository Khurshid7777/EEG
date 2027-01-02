"""Increment 232: the real recording of brain and muscle on the page, with the suppositions that failed."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
J = json.loads((ROOT / "scripts/nerve_joint.json").read_text(encoding="utf-8"))


def test_the_curves_say_what_the_numbers_say():
    t = np.array(J["t"])
    left, muscle = np.array(J["left"]), np.array(J["muscle"])
    assert len(t) == len(left) == len(J["right"]) == len(muscle) and J["group"]["shown"] == 3
    work = (t >= 0) & (t < .5)
    assert abs(left[work].mean() - 1 - J["group"]["mean_c3"]) < .06, "the usual person, not the best one"
    assert left[(t >= -.3) & (t < -.1)].mean() < .95 and muscle[t < -.3].max() < 3 < muscle[t > .3].max()


def test_the_page_tells_the_failures_too():
    ui = (ROOT / "scripts/nerve_joint_ui.js").read_text(encoding="utf-8")
    g = J["group"]
    assert (g["n"], g["h1"], g["h2"], g["h3"], g["h4"]) == (11, 10, 7, 8, 3)
    for w in ("g=J.group", "${g.h1} из", "${g.h2} из", "${g.h3} из", "${g.h4} из", "Не подтвердилось", "здоров", "сторон", "больного"):
        assert w in ui, w
    page = (ROOT / "docs/nerve_path.html").read_text(encoding="utf-8")
    assert 'id="joint"' in page and "sdata.2014.47" in page
