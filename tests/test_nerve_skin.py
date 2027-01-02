"""Increment 183: the map of numbness."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_exam as exam  # noqa: E402
import nerve_skin as skin  # noqa: E402

RUN = """const X=require(process.argv[1]),fs=require('fs'),d=JSON.parse(fs.readFileSync(process.argv[2])),P=X.skinPlaces(d.S,d.pos),W=X.skinWeights(d.pos,d.faces);
const out=(d.paint||[]).map(l=>{const a=new Uint8Array(W.length);for(const i of l)a[i]=1;return X.rankSkin(P,a,W).slice(0,4).map(h=>h.id)});
console.log(JSON.stringify({places:d.want?P.map(p=>[p.id,Array.from(p.mask).flatMap((x,i)=>x?[i]:[])]):null,out}))"""


@pytest.fixture(scope="module")
def figure():
    import build_nerve_page as b

    v, n, f = b.figure()
    return v, n, f, skin.areas(v, n)


@pytest.fixture(scope="module")
def ask(figure, tmp_path_factory):
    if not shutil.which("node"):
        pytest.skip("node is needed to run the rules of the page")
    v, _, f, a = figure
    base = {"S": {"nerve": a["nerve"].tolist(), "root": a["root"].tolist(), "names": skin.NERVE_AREAS, "roots": skin.ROOT_AREAS}, "pos": np.round(v, 4).ravel().tolist(), "faces": f.ravel().tolist()}

    def run(paint, want=False):
        p = tmp_path_factory.mktemp("s") / "d.json"
        p.write_text(json.dumps({**base, "paint": [np.asarray(x).tolist() for x in paint], "want": want}))
        r = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts/nerve_skin.js"), str(p)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-500:]
        return json.loads(r.stdout)
    return run


def test_the_figure_is_closed_and_fits_the_page(figure):
    v, _, f, _ = figure
    assert len(v) < 65536
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    assert (np.unique(e, axis=0, return_counts=True)[1] % 2 == 0).all()          # a crack would leave an edge with one face


def test_the_map_agrees_with_the_points_of_the_examination(figure):
    v, _, _, a = figure
    for k, p in skin.POINTS.items():
        i = np.argmin(((v - p) ** 2).sum(1))
        key, root = skin.NERVE_AREAS[a["nerve"][i]][0], skin.ROOT_AREAS[a["root"][i]]
        assert key in exam.TESTS[k][4] and (not exam.TESTS[k][5] or root in exam.TESTS[k][5] or (k, root) == ("s_index", "C6")), (k, key, root)


def test_both_sides_are_the_same(figure):
    v, _, f, a = figure                                                   # a real body: not the count of points but the surface
    w = np.zeros(len(v))
    for k in range(3):
        np.add.at(w, f[:, k], np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 6)
    for k in a:
        left, right = (np.bincount(a[k][s], w[s], minlength=30) * 1e4 for s in (v[:, 0] > .002, v[:, 0] < -.002))
        assert (np.abs(left - right) <= 2 + .10 * left).all(), (k, left, right)


def test_a_whole_area_is_recognised(ask):
    places = ask([], want=True)["places"]
    got = ask([m for _, m in places])["out"]
    wrong = [(p, g) for (p, _), g in zip(places, got) if g[0] != p]
    assert not wrong, wrong


def test_typical_drawings(figure, ask):
    v, n, _, a = figure
    x, y, z = v.T
    name = lambda k: next(i for i, r in enumerate(skin.NERVE_AREAS) if r[1] == k)  # noqa: E731
    med = np.flatnonzero((a["nerve"] == name("Срединный")) & (x > 0) & (y < .79))
    feet = np.flatnonzero((np.abs(x) < .2) & (y < .10))
    glove = np.flatnonzero((x > .25) & (y < .90))
    half = np.flatnonzero(x > 0)
    legs = np.flatnonzero((y < 1.11) & ~((np.abs(x) > .2)))
    got = ask([med, feet, glove, half, legs])["out"]
    assert got[0][0] == f"n{name('Срединный')}|L" and got[1][0].startswith("stocking") and got[2][0] == "hand|L" and got[3][0] == "half|L" and got[4][0].startswith("level")
