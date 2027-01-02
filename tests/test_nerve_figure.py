"""Increment 245: the figure is a real body fitted to the page; the nerves must stay inside it."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_nerve_page as b  # noqa: E402
import nerve_exam as exam  # noqa: E402
from make_nerve_body import inside  # noqa: E402
from nerve_atlas import COURSE, SITES  # noqa: E402


@pytest.fixture(scope="module")
def skin():
    v, _, f = b.figure()
    return v, f, cKDTree(v)


def outside(skin, pts):
    """Metres outside the skin; negative inside."""
    v, f, tree = skin
    pts = np.atleast_2d(np.asarray(pts, float))
    return np.where(inside(v, f, pts), -1, 1) * tree.query(pts)[0]


def part(name):
    d = json.loads(b.BODY.read_text(encoding="utf-8"))
    d = d["flesh"][name] if "|" in name else d[name]
    return np.frombuffer(base64.b64decode(d["p"]), "<i2").reshape(-1, 3) / 1e4


def test_every_nerve_runs_inside_the_real_body(skin):
    for s in (1, -1):
        keys, pts = [], []
        for k, (lines, _, _) in COURSE.items():
            for line in lines:
                for p, q in zip(line[:-1], line[1:]):
                    pts += [np.array(p), (np.array(p) + q) / 2, np.array(q)]
                    keys += [k] * 3
        d = outside(skin, np.array(pts) * [s, 1, 1])
        assert d.max() < .006, (keys[d.argmax()], s, d.max())


def test_places_where_nerves_are_pressed_are_in_the_body(skin):
    d = outside(skin, [p for x in SITES.values() for _, p in x])
    assert d.max() < .006


def test_bones_are_under_the_skin(skin):
    assert outside(skin, part("bones")[::4]).max() < .002


def test_nerves_pass_the_bones_where_they_are_pressed():
    """The neck of the fibula, the groove of the elbow, the spiral of the humerus: there the nerve lies on the bone."""
    tree = cKDTree(part("bones"))
    for p in ([.146, .43, -.012], SITES["ulnar"][0][1], SITES["radial"][0][1], SITES["axillary"][0][1]):
        assert tree.query(p)[0] < .020, p


def test_every_muscle_of_the_page_is_there_and_in_its_place():
    for k, (line, _) in exam.MUSCLES.items():
        if k in ("brow", "eye", "smile", "bite"):                          # not in the source, drawn as before
            continue
        for side, s in (("L", 1), ("R", -1)):
            v = part(f"{k}|{side}")
            mid = np.array(line[len(line) // 2]) * [s, 1, 1]
            assert np.linalg.norm(v - mid, axis=1).min() < .025, (k, side)


def test_the_source_is_named():
    s = (ROOT / "docs/nerve_path.html").read_text(encoding="utf-8")
    assert "BodyParts3D" in s and "CC BY 4.0" in s and "ход нервов нарисован упрощённо" in s
