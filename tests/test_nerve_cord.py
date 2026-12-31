"""Increment 195: the spinal cord in section. The pictures of the textbook syndromes were written down before the rules of the page."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_cord as cord  # noqa: E402
from build_nerve_page import exam_data  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
RUN = """const C=require(process.argv[1]),X=require(process.argv[2]),fs=require('fs'),d=JSON.parse(fs.readFileSync(0));
console.log(JSON.stringify(d.jobs.map(j=>{const parts=j.preset?C.cordPreset(d.cord,j.preset,j.side||'L'):j.parts,s=C.cordState(d.E,{level:C.CORD.indexOf(j.level),n:j.n||1,parts:new Set(parts),early:!!j.early}),m=C.cordMarks(d.E,s),r=X.rank(d.E,m);
const roots=o=>Object.fromEntries(['L','R'].map(h=>[h,C.CORD.filter((_,i)=>o[h][i])]));return {pain:roots(s.pain),vib:roots(s.vib),power:s.power,reflex:s.reflex,signs:s.signs,marks:m,top:r.slice(0,3).map(h=>h.id),urgent:X.urgent(m),hurry:C.cordHurry(d.cord,j.preset||"",s),parts:[...C.cordParts(C.CORD.indexOf(j.level))]}})))"""


def ask(*jobs):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts/nerve_cord.js"), str(ROOT / "scripts/nerve_exam.js")], input=json.dumps({"E": exam_data(), "cord": cord.data(), "jobs": jobs}), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout)


def one(**j):
    return ask(j)[0]


ALL = [*(f"C{i}" for i in range(2, 9)), *(f"T{i}" for i in range(1, 13)), *(f"L{i}" for i in range(1, 6)), "S1", "S2", "S3"]
below = lambda r: ALL[ALL.index(r):]  # noqa: E731


def test_half_of_the_cord():
    """Brown-Sequard, left, T8: weakness, vibration and position on the left; pain and cold on the right from one or two segments below."""
    r = one(preset="half", side="L", level="T8")
    assert r["vib"] == {"L": below("T8"), "R": []}
    assert r["pain"]["R"] == below("T10") and r["pain"]["L"] == ["T8"]                 # on the side of the damage only the segment itself
    assert r["power"]["knee_ext|L"] == "high" and "knee_ext|R" not in r["power"] and "fing_abd|L" not in r["power"]
    assert r["reflex"]["r_knee|L"] == "high" and "babinski|L" in r["signs"] and "babinski|R" not in r["signs"] and "bladder" not in r["signs"]
    assert r["top"][0] == "cord_half|L"


def test_half_in_the_neck():
    r = one(preset="half", side="R", level="C8")
    assert r["power"]["ring|R"] == "low" and r["power"]["knee_ext|R"] == "high" and "sh_abd|R" not in r["power"]
    assert "horner|R" in r["signs"] and "horner|L" not in r["signs"] and r["top"][0] == "cord_half|R"


def test_the_whole_cord():
    r = one(preset="full", level="T10", n=1)
    for h in "LR":
        assert r["pain"][h] == below("T10") == r["vib"][h] and r["power"][f"foot_up|{h}"] == "high" and f"elb_ext|{h}" not in r["power"]
    assert {"bladder", "level"} <= set(r["signs"]) and "breath" not in r["signs"] and r["top"][0] == "cord" and r["urgent"]
    assert "breath" in one(preset="full", level="C4")["signs"]


def test_the_middle_of_the_cord():
    """Syringomyelia, C5-T1: a "cape" without pain and cold on both sides, touch and vibration kept, legs untouched."""
    r = one(preset="middle", level="C5", n=5)
    for h in "LR":
        assert set(r["pain"][h]) >= {"C5", "C6", "C7", "C8", "T1"} and not set(r["pain"][h]) & {"C3", "T5", "L1", "L5", "S1", "S3"}
        assert r["vib"][h] == []
    assert r["power"] == {} and "bladder" not in r["signs"] and "babinski|L" not in r["signs"]


def test_a_large_middle_lesion_of_the_neck_arms_worse_than_legs():
    r = one(preset="middle_big", level="C5", n=4)
    assert r["power"]["fing_ext|L"] == "low" and r["power"]["elb_flex|R"] == "low"
    assert "foot_up|L" not in r["power"] and not {"L5", "S1", "S3"} & set(r["pain"]["L"])                     # the sacral fibres lie outside


def test_the_front_of_the_cord():
    """Anterior spinal artery: strength and pain are gone on both sides, vibration and position stay."""
    r = one(preset="front", level="T6")
    for h in "LR":
        assert r["vib"][h] == [] and set(below("T8")) <= set(r["pain"][h]) and r["power"][f"hip_flex|{h}"] == "high"
    assert "bladder" in r["signs"]


def test_the_back_of_the_cord():
    r = one(preset="back", level="T4")
    assert r["vib"]["L"] == r["vib"]["R"] == below("T4") and r["pain"] == {"L": [], "R": []} and r["power"] == {} and "closed" in r["signs"]


def test_back_and_sides_as_with_too_little_b12():
    r = one(preset="back_side", level="T4")
    assert r["vib"]["L"] == below("T4") and r["pain"]["L"] == [] and r["power"]["foot_up|L"] == "high" and "babinski|R" in r["signs"]


def test_motor_neurons():
    """ALS: wasting at the level, brisk below, feeling and bladder untouched."""
    r = one(preset="neuron", level="C5", n=5)
    assert r["pain"] == r["vib"] == {"L": [], "R": []} and r["power"]["fing_abd|L"] == "low" and r["power"]["knee_ext|L"] == "high"
    assert not {"bladder", "horner|L", "horner|R"} & set(r["signs"])


def test_front_horns_alone():
    r = one(preset="horn", side="L", level="L2", n=3)
    assert r["power"]["knee_ext|L"] == "low" and r["reflex"]["r_knee|L"] == "low" and "knee_ext|R" not in r["power"] and "babinski|L" not in r["signs"] and r["pain"]["L"] == []


def test_the_end_of_the_cord():
    r = one(preset="conus", level="S2", n=2)
    assert r["pain"]["L"] == ["S2", "S3"] and "bladder" in r["signs"] and "saddle" in r["signs"] and "closed" not in r["signs"] and r["power"] == {} and "babinski|L" not in r["signs"] and r["urgent"]


def test_the_first_days_look_different():
    """Spinal shock: weak and limp, reflexes gone."""
    r = one(preset="full", level="T10", early=True)
    assert r["reflex"]["r_knee|L"] == "low" and r["power"]["knee_ext|L"] == "early" and "babinski|L" not in r["signs"] and r["urgent"]


def test_nothing_is_lost_above_the_damage_and_the_sides_are_mirrored():
    jobs = [dict(preset=p, side=s, level=q, n=2) for p in cord.PRESETS for s in "LR" for q in ("C4", "C7", "T3", "T11", "L3", "S1")]
    out = ask(*jobs)
    for j, r in zip(jobs, out):
        k = ALL.index(j["level"])
        for o in (r["pain"], r["vib"]):
            assert all(ALL.index(x) >= k for h in "LR" for x in o[h]), j
    flip = lambda o: {(k.replace("|L", "|#").replace("|R", "|L").replace("|#", "|R")): v for k, v in o.items()}  # noqa: E731
    for (a, b) in [(i, i + 6) for i in range(len(jobs)) if jobs[i]["side"] == "L"]:
        assert flip(out[a]["power"]) == out[b]["power"] and out[a]["pain"]["L"] == out[b]["pain"]["R"] and out[a]["vib"]["L"] == out[b]["vib"]["R"]


def test_the_hurry_is_told_where_it_belongs():
    """The examination speaks of the cauda equina here; the cord page once repeated that for T8 and was silent about a half of the cord."""
    r = {k: one(preset=k, level=p["level"], n=p["n"])["hurry"] for k, p in cord.PRESETS.items()}
    assert {k for k, v in r.items() if v} == {k for k, p in cord.PRESETS.items() if p["urgent"]}
    assert "МРТ" in r["half"] and not any("хвост" in v for v in r.values())
    assert one(parts=["leg|L", "leg|R", "pl|L", "pl|R"], level="T8")["hurry"] and not one(parts=["fg|L"], level="T8")["hurry"] and not one(parts=[], level="T8")["hurry"]


def test_paths_of_the_arms_are_drawn_only_where_they_exist():
    assert "fc|L" in one(parts=[], level="C5")["parts"] and "fc|L" not in one(parts=[], level="T8")["parts"] and "sym|L" not in one(parts=[], level="L4")["parts"]


def test_texts():
    for k, p in cord.PRESETS.items():
        assert p["name"] and p["why"] and p["clue"] and not any(w in p["why"] + p["clue"] for w in ("лечить", "назнач", "мг ")), k
    assert [k for k, p in cord.PRESETS.items() if p["urgent"]] == ["full", "half", "middle_big", "front", "conus"]
    assert set(cord.VERTEBRA) == set(ALL)
