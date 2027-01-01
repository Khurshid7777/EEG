"""Increment 211: dangerous pictures the page used to pass in silence. Found by an independent cold review; written before the repair."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_enmg as enmg  # noqa: E402
from build_nerve_page import exam_data  # noqa: E402
from nerve_conditions import CONDITIONS  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
E = exam_data()
RUN = """const X=require(process.argv[1]+'/nerve_exam.js'),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(d.asks.map(m=>({u:X.urgent(m),ids:X.rank(d.E,m).map(h=>h.id)}))))"""
bad = lambda *k: {x if "|" in x else x + "|M": "bad" for x in k}  # noqa: E731
two = lambda v, *k: {f"{x}|{s}": v for x in k for s in "LR"}  # noqa: E731


def many(*marks):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], capture_output=True, text=True, input=json.dumps({"E": E, "asks": marks}))
    assert p.returncode == 0, p.stderr[-600:]
    return json.loads(p.stdout)


def says(word, *marks):
    for m, r in zip(marks, many(*marks)):
        assert any(word in t for t in r["u"]), (m, r["u"])


def test_a_stroke_that_passed():
    says("даже если сейчас всё в порядке", bad("passed"), {**bad("passed"), "smile|L": "ok"})


def test_sudden_onset_with_any_loss_is_a_stroke_until_excluded():
    says("инсульт", *[bad("sudden", x) for x in ("diplopia", "closed", "vertigo", "foot_down|R", "s_sole|R", "knee_flex|R", "thumb_abd|R", "s_little|R", "tongue|R", "horner|L", "pain_arm|R", "ptosis|R", "ataxia_leg|L", "field|R")], bad("vertigo"))
    assert many(bad("sudden", "tinel_wrist|R"), bad("sudden", "slr|R"))[0]["u"] == []


def test_lid_double_vision_and_a_wide_pupil():
    says("аневризм", bad("ptosis|R", "diplopia"), bad("ptosis|R", "pupil|R"), bad("ptosis|R", "diplopia", "pupil|R", "headache"))
    r = many(bad("ptosis|R", "diplopia", "pupil|R"), bad("ptosis|L", "ptosis|R", "diplopia", "fatigue"))
    assert r[0]["ids"][0] == "oculomotor|R" and r[1]["ids"][0] == "junction" and not any("аневризм" in t for t in r[1]["u"])
    says("кровоизлияние", bad("headache"))


def test_bladder_question_covers_retention_and_names_the_whole_spine():
    assert "не может помочиться" in E["midline"]["saddle"]["name"]
    says("всего позвоночника", bad("saddle"))
    says("конского хвоста", {**two("bad", "slr"), "foot_down|R": "bad", "toe_up|L": "bad", **two("low", "r_ankle")})


def test_weak_limbs_with_lost_reflexes():
    legs, arms = {**two("bad", "foot_up", "knee_ext", "hip_flex"), **two("low", "r_knee", "r_ankle")}, {**two("bad", "sh_abd", "elb_flex", "fing_ext"), **two("low", "r_biceps")}
    says("дыхан", legs, arms, {**arms, **bad("rising")}, bad("rising"))
    assert many({**two("low", "r_ankle"), **two("bad", "s_sole")})[0]["u"] == [], "an old neuropathy of the feet is not an alarm"


def test_breathing_comes_before_stroke_when_weakness_grows():
    r = many({**two("bad", "smile", "fing_ext", "sh_abd"), **bad("rising"), **two("low", "r_knee", "r_ankle")})[0]
    assert "дыхан" in r["u"][0]
    m = many(bad("speech", "fatigue", "ptosis|L", "ptosis|R"))[0]["u"]
    assert m and "миастенич" in m[0] and not any("инсульт" in t for t in m)


def test_spinal_shock():
    r = many({**bad("sudden", "level"), **two("bad", "foot_up", "knee_ext", "hip_flex", "s_sole", "s_foot_top"), **two("low", "r_knee", "r_ankle"), **two("ok", "babinski")})[0]
    assert r["ids"][0] == "cord" and any("спинн" in t for t in r["u"])


def test_half_of_the_cord():
    says("спинного мозга", {**bad("foot_up|R", "knee_ext|R", "babinski|R", "pain_leg|L"), "r_knee|R": "high"})


def test_seizure_horner_and_cold_limb():
    says("первый в жизни", bad("seizure"), bad("seizure", "sudden"))
    says("сонной артерии", bad("horner|R"))
    says("скорую", bad("cold"))


def test_wrists_are_not_a_disease_of_all_nerves():
    def ids(v):
        p = subprocess.run(["node", "-e", "const N=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(N.enmgRead(d.D,d.E,d.v,'preston').places.map(p=>p.id)))", str(ROOT / "scripts/nerve_enmg.js")],
                           capture_output=True, text=True, input=json.dumps({"D": enmg.data(), "E": E, "v": v}))
        return json.loads(p.stdout)

    two_w = {**enmg.HEALTHY, **{f"median.{k}|{s}": x for k, x in (("dml", 7.2), ("f", 39), ("scv", 30), ("amp", 5), ("ampp", 4.8)) for s in "LR"}}
    assert sorted(ids(two_w)) == ["median|L", "median|R"]
    w_e = {**enmg.HEALTHY, "median.dml|R": 7.2, "median.f|R": 39, "median.scv|R": 30, "ulnar.cve|R": 30, "ulnar.ampe|R": 4, "ulnar.f|R": 39}
    assert sorted(ids(w_e)) == ["median|R", "ulnar|R"]


def test_missing_illnesses_are_there_and_hurried():
    c = {x[0]: x for x in CONDITIONS}
    for word in ("Преходящая", "витамина B1", "Аневризма", "без крови"):
        hit = [x for n, x in c.items() if word in n]
        assert hit and hit[0][6] is True, word
    assert c["Паралич Белла"][6] is True and "трое суток" in c["Паралич Белла"][3]
    assert next(x for n, x in c.items() if "лишай" in n)[6] is True


# ---- found by a first-time user
def test_closed_artery_agrees_with_the_examination():
    import nerve_vessels as ves

    run = """const V=require(process.argv[1]+'/nerve_vessels.js'),X=require(process.argv[1]+'/nerve_exam.js'),d=JSON.parse(require('fs').readFileSync(0)),b=x=>new Uint8Array(Buffer.from(x,'base64'));
const M={p:Float32Array.from(new Int16Array(b(d.mesh.p).buffer),x=>x/2e4),s:b(d.mesh.s),c:b(d.mesh.c),t:b(d.t),area:d.area},X0=V.vesPrepare(M,d.mesh.electrodes),o={};
for(const k in d.ves.arteries)for(const s of 'LR'){const r=X.rank(d.E,V.vesMarks(d.E,V.vesState(d.ves,X0,k,s)));o[k+s]=[r[0].id,r[0].left]}console.log(JSON.stringify(o))"""
    m = ves.mesh()
    p = subprocess.run(["node", "-e", run, str(ROOT / "scripts")], capture_output=True, text=True,
                       input=json.dumps({"mesh": json.loads(ves.MESH.read_text()), "t": ves.b64(ves.territories(m)), "area": ves.areas(m).round(5).tolist(), "ves": ves.data(), "E": E}))
    assert p.returncode == 0, p.stderr[-500:]
    r = json.loads(p.stdout)
    for s in "LR":
        assert r["mca" + s][0] == r["ica" + s][0] == "hemisphere|" + s and r["basilar" + s][0] == "stem_both" and r["pica" + s][0] == "brainstem|" + s and r["lac" + s][0] == "capsule|" + s
        assert all(r[k + s][1] == [] for k in ("mca", "ica", "basilar")), r


def test_eeg_without_a_place_names_no_place():
    run = """const p=process.argv[1]+'/nerve_',X=require(p+'exam.js'),W=require(p+'whole.js'),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(d.a.map(e=>W.wholeRead(d.D,{exam:d.E},{marks:{},eeg:e},{rank:X.rank,urgent:X.urgent}))))"""
    import nerve_whole as whole

    p = subprocess.run(["node", "-e", run, str(ROOT / "scripts")], capture_output=True, text=True, input=json.dumps({"D": whole.data(), "E": E, "a": [{"kind": "slow"}, {"kind": "slow", "area": "temporal"}, {"kind": "slow", "area": "temporal", "side": "R"}]}))
    assert p.returncode == 0, p.stderr[-500:]
    a, b, c = json.loads(p.stdout)
    assert a["places"] == b["places"] == [] and "укажите" in a["tests"]["eeg"]["text"] and c["places"][0]["id"] == "eeg:temporal|R"
