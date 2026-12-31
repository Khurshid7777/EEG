"""Increment 198: arteries of the brain. The textbook pictures were written before the rules; sizes are compared with a published atlas."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_vessels as ves  # noqa: E402
from build_nerve_page import exam_data  # noqa: E402

node = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
RUN = """const V=require(process.argv[1]),X=require(process.argv[2]),fs=require('fs'),d=JSON.parse(fs.readFileSync(0)),b=x=>new Uint8Array(Buffer.from(x,'base64'));
const M={p:Float32Array.from(new Int16Array(b(d.mesh.p).buffer),x=>x/2e4),s:b(d.mesh.s),c:b(d.mesh.c),t:b(d.t),area:d.area},X0=V.vesPrepare(M,d.mesh.electrodes);
const out={};for(const k of Object.keys(d.ves.arteries))for(const s of 'LR'){const r=V.vesState(d.ves,X0,k,s),m=V.vesMarks(d.E,r);out[k+s]={...r,marks:m,top:X.rank(d.E,m).slice(0,3).map(h=>h.id),urgent:X.urgent(m)}}console.log(JSON.stringify(out))"""


@pytest.fixture(scope="module")
def mesh():
    return ves.mesh()


@pytest.fixture(scope="module")
def said(mesh):
    m = json.loads(ves.MESH.read_text(encoding="utf-8"))
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts/nerve_vessels.js"), str(ROOT / "scripts/nerve_exam.js")], capture_output=True, text=True,
                       input=json.dumps({"mesh": m, "t": ves.b64(ves.territories(mesh)), "area": ves.areas(mesh).round(5).tolist(), "ves": ves.data(), "E": exam_data()}))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


def test_sizes_agree_with_the_published_atlas(mesh):
    """Kim 2018, 1160 patients: middle about 54% of the hemispheres, anterior and posterior about 13% each, i.e. 67 : 16 : 16."""
    t, a = ves.territories(mesh), ves.areas(mesh)
    share = {k: a[np.isin(t, v)].sum() / a[t > 0].sum() for k, v in {"aca": [1], "mca": [2, 3], "pca": [4]}.items()}
    assert .57 <= share["mca"] <= .76 and .11 <= share["aca"] <= .24 and .10 <= share["pca"] <= .22, share
    for h in (mesh["p"][:, 0] > 0, mesh["p"][:, 0] < 0):
        assert abs(a[h & np.isin(t, [2, 3])].sum() / a[h & (t > 0)].sum() - share["mca"]) < .04


def test_known_places_belong_to_the_textbook_artery(mesh):
    t, c, p, names = ves.territories(mesh), mesh["c"], mesh["p"], mesh["centers"]
    of = lambda n, w=None: np.bincount(t[(c == names.index(n) + 1) & (True if w is None else w)], minlength=5) / max(1, ((c == names.index(n) + 1) & (True if w is None else w)).sum())  # noqa: E731
    x, y = np.abs(p[:, 0]), p[:, 1]
    assert of("vision")[4] > .85 and of("broca")[2] > .85 and of("wernicke")[3] > .85 and of("hearing")[3] > .7
    for n in ("movement", "sensation"):
        assert of(n, x < .15)[1] > .85 and of(n, (x > .15) & (y > .45) & (y < .645))[2] > .7 and of(n, (y > .13) & (y < .45) & (x > .3))[2] > .85


@node
def test_middle_cerebral_artery(said):
    """Trunk, left: right face, arm and leg weak, speech gone, field lost on the right, eyes turned to the damaged side."""
    r = said["mcaL"]
    assert {"face", "arm", "leg"} == set(r["weak"]) and r["side"] == "R" and r["speech"] == "all" and r["field"] == "half" and r["gaze"] and not r["neglect"]
    assert "sudden|M" in r["marks"] and r["urgent"] and {"C3", "T3"} <= set(r["eeg"]) and not {"C4", "T4", "O2"} & set(r["eeg"])
    q = said["mcaR"]
    assert q["side"] == "L" and q["speech"] == "" and q["neglect"] and "C4" in q["eeg"]


@node
def test_branches_of_the_middle_artery(said):
    u, d = said["mca_supL"], said["mca_infL"]
    assert {"face", "arm"} <= set(u["weak"]) and "leg" not in u["weak"] and u["speech"] == "say" and u["field"] == ""
    assert d["weak"] == [] and d["speech"] == "understand" and d["field"] in ("half", "upper")
    assert said["mca_infR"]["neglect"] and said["mca_infR"]["speech"] == ""


@node
def test_anterior_artery(said):
    r = said["acaL"]
    assert r["weak"] == ["leg"] and r["speech"] == "" and r["field"] == "" and r["top"][0] == "brain_leg|L"


@node
def test_posterior_artery(said):
    r = said["pcaR"]
    assert r["weak"] == [] and r["field"] == "half" and r["side"] == "L" and "O2" in r["eeg"] and "O1" not in r["eeg"] and r["top"][0] == "brain_vision|R"


@node
def test_carotid_is_the_middle_and_the_anterior_together(said):
    r = said["icaL"]
    assert set(r["weak"]) == {"face", "arm", "leg"} and r["speech"] == "all" and r["eye"] == "L"


@node
def test_small_deep_stroke(said):
    """Pure motor lacune: face, arm and leg alike, feeling, speech and EEG spared."""
    r = said["lacL"]
    assert set(r["weak"]) == {"face", "arm", "leg"} and r["numb"] == [] and r["speech"] == "" and r["field"] == "" and r["eeg"] == [] and r["top"][0] == "capsule|L"


@node
def test_border_zones(said):
    r = said["borderL"]
    assert "face" not in r["weak"] and r["weak"] == ["arm_top", "leg_top"]


@node
def test_brainstem(said):
    b, w = said["basilarL"], said["picaL"]
    assert b["both"] and b["conscious"] and b["eeg"] == []
    assert w["weak"] == [] and {"horner|L", "ataxia_arm|L", "ataxia_leg|L", "pain_arm|R", "pain_leg|R", "breath|M"} <= set(w["marks"]) and w["top"][0] == "brainstem|L"
    assert w["urgent"] and b["urgent"]


@node
def test_the_sides_are_mirrored_except_speech_and_neglect(said):
    for k in ves.ARTERIES:
        a, b = said[k + "L"], said[k + "R"]
        assert a["weak"] == b["weak"] and a["field"] == b["field"] and a["side"] != b["side"]
        assert len(a["eeg"]) == len(b["eeg"])


def test_texts():
    assert set(ves.ARTERIES) == {"mca", "mca_sup", "mca_inf", "aca", "pca", "ica", "lac", "border", "basilar", "pica"}
    for k, a in ves.ARTERIES.items():
        assert a["name"] and a["clue"] and a["eeg"] and not any(w in (a["clue"] + a["eeg"]).lower() for w in ("тромболи", "аспирин", "назнач", " мг")), k
