"""Increment 246: one place on a nerve, what happened there, visit after visit."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_enmg as enmg  # noqa: E402
import nerve_exam as exam  # noqa: E402
import nerve_spot as spot  # noqa: E402
from nerve_atlas import COURSE, SITES  # noqa: E402

B = spot.data()
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node runs the rules of the page")


def js(code: str, **d):
    head = "const d=JSON.parse(require('fs').readFileSync(0)),S=require(process.argv[1]+'/nerve_spot.js'),M=require(process.argv[1]+'/nerve_enmg.js');console.log(JSON.stringify((()=>{%s})()))" % code
    r = subprocess.run(["node", "-e", head, str(ROOT / "scripts")], input=json.dumps({"B": B, "G": enmg.data(), **d}), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-600:]
    return json.loads(r.stdout)


def dense(line, n=9):
    return [[*np.round(np.array(p) + (np.array(q) - p) * t, 6)] for p, q in zip(line[:-1], line[1:]) for t in np.linspace(0, 1, n, endpoint=False)] + [list(line[-1])]


def visit(**k):
    return {"d": "2027-01-02", "id": "fibular_knee", "side": "L", "kind": "", "force": "", "numb": "", "note": "", **k}


def test_every_place_of_pressure_is_there():
    assert len(B["places"]) == sum(len(v) for v in SITES.values()) == 18
    assert {(p["nerve"], p["where"]) for p in B["places"].values()} == {(k, s[0]) for k, v in SITES.items() for s in v}


def test_muscles_of_a_place_belong_to_its_nerve():
    for k, p in B["places"].items():
        own = {t[6] for t in exam.TESTS.values() if t[0] == "power" and p["nerve"] in t[4]}
        assert set(p["muscles"]) <= own and all(i < len(COURSE[p["nerve"]][1]) for i in p["skin"]), k
    m = {k: set(p["muscles"]) for k, p in B["places"].items()}
    assert m["ulnar_wrist"] < m["ulnar_elbow"] and m["radial_arm"] < m["radial_axilla"] and m["deep_radial"] < m["radial_arm"] and m["fibular_knee"] < m["sciatic_buttock"]
    assert "fing_flex" not in m["median_wrist"] and not m["tibial_ankle"] and not m["lateral_cutaneous"]


def test_only_what_is_below_the_place_changes():
    for k, p in B["places"].items():
        lines = [dense(x) for n in [p["nerve"], *p["with"]] for x in COURSE[n][0]]
        t = js("return S.spotTree(d.lines,d.at)", lines=lines, at=p["at"])
        assert [len(x) for x in t] == [len(x) for x in lines], k
        pts, got = np.array([q for x in lines for q in x]), np.array([q for x in t for q in x])
        below, far = got[:, 1] == 1, np.linalg.norm(pts - p["at"], axis=1)
        assert below.any() and not below.all() and (got[below, 0] >= -1e-9).all(), k
        assert (np.abs(got[:, 0]) < 3).all(), (k, "a line is cut off from the nerve")
        assert not below[got[:, 0] < -.001].any(), k
        # limbs: the signal goes down from the body, so nothing well above the place may change
        if p["part"] in ("hand", "leg") and k != "suprascapular":
            assert pts[below, 1].max() < p["at"][1] + .012, k
            assert pts[:, 1].min() > p["at"][1] - .05 or below[pts[:, 1].argmin()], (k, "the lowest point must depend on the place")
        assert far[below].min() < .012, k
    # the median nerve: branches of the palm are below the wrist; a place on one finger leaves the others alone
    lines = [dense(x) for x in COURSE["median"][0]]
    one = js("return S.spotTree(d.lines,d.at)", lines=lines, at=lines[4][-6])
    assert any(q[1] for q in one[4]) and not any(q[1] for i, x in enumerate(one) if i != 4 for q in x)


def test_the_signal_below_a_place():
    f = {k: js("return S.spotFlow(d.B,d.v)", v=visit(kind=k)) for k in ("", *B["kinds"])}
    assert f[""] == {"pass": 7, "late": False, "gone": False, "hurt": False}
    assert f["slow"]["pass"] == 7 and f["slow"]["late"] and not f["slow"]["gone"]
    assert 0 < f["block"]["pass"] < 7 and not f["block"]["gone"] and 0 < f["loss"]["pass"] < 7 and f["loss"]["gone"] and f["none"]["pass"] == 0


def test_conduction_studies_name_the_place():
    P = enmg.presets()
    say = lambda v: js("return S.spotEnmg(d.B,M.enmgRead(d.G,d.E,d.v,'preston',{}))", v=v, E=__import__("build_nerve_page").exam_data())  # noqa: E731
    want = {"wrist": ("median_wrist", "R", "slow"), "elbow": ("ulnar_elbow", "L", "block"), "knee": ("fibular_knee", "R", "block")}
    for k, w in want.items():
        got = say(P[k]["v"])
        assert [(x["id"], x["side"], x["kind"]) for x in got] == [w], (k, got)
    for k in ("ok", "root", "poly", "sheath", "neuron", "muscle", "cold", "junction", "myotonia", "face", "scatter", "sparing", "release"):
        assert say(P[k]["v"]) == [], k
    assert "погибнуть" in say(P["wrist"]["v"])[0]["why"]
    ok = P["ok"]["v"]
    # weak fibres of one nerve do not show where: no place is offered
    for more in ({"ulnar.samp|L": 5}, {"median.samp|L": 8}, {"fibular.amp|L": 1.0, "fibular.ampp|L": .9, "fibular.ampe|L": .9}):
        assert say({**ok, **more}) == [], more
    full = say({**ok, "ulnar.ampe|L": 0, "ulnar.cve|L": 30})
    assert [x["kind"] for x in full] == ["none"] and "первые дни" in full[0]["why"]
    half = say({**ok, "ulnar.cve|L": 30, "ulnar.ampe|L": 5})[0]
    assert half["kind"] == "block" and "повторяют" in half["why"]
    both = [x for x in say({**ok, "ulnar.cve|L": 30, "ulnar.amp|L": 3, "ulnar.ampp|L": 2.9, "ulnar.ampe|L": .5}) if x["id"] == "ulnar_elbow"]
    assert both and both[0]["kind"] == "loss" and "ещё слабее" in both[0]["why"]
    zero = [x for x in say({**ok, "median.amp|R": 0, "median.ampp|R": 0, "median.samp|R": 0}) if x["id"] == "median_wrist"]
    assert all(x["kind"] != "none" and "к другим мышцам" in x["why"] for x in zero)
    bare = [x for x in say({"dist": "yes", "temp_hand": 33, "age": 45, **{f"{k}|R": v for k, v in {"median.dml": 5.6, "ulnar.dml": 2.5, "ulnar.cv": 59, "median.cv": 56}.items()}}) if x["id"] == "median_wrist"]
    assert all("не внесён" in x["why"] for x in bare)


def test_words_that_do_not_fit_the_picture_are_noticed():
    w = lambda eeg=None, **k: js("return S.spotRead(d.B,d.v,d.G,d.e)", v=visit(**k), e=eeg or {})  # noqa: E731
    assert w(kind="slow", force="5")["warn"] == [] and len(w(kind="slow", force="3")["warn"]) == 1
    assert len(w(kind="none", force="4", numb="no")["warn"]) == 2 and w(kind="none", force="0", numb="full")["warn"] == []
    assert all("либо" in x for x in w(kind="none", force="4", numb="no")["warn"])
    assert w(kind="loss", force="2", numb="part")["warn"] == [] and len(w(kind="loss", force="5")["warn"]) == 1
    assert len(w(id="lateral_cutaneous", force="3")["warn"]) == 1 and len(w(id="deep_radial", numb="part")["warn"]) == 1
    assert "не виден" in w()["eeg"] and "Инсульт" in w({"kind": "ok"})["eeg"] and "сонливость" in w({"kind": "slow"})["eeg"]
    assert "не входит" in w(id="axillary")["enmg"] and "не входит" not in w()["enmg"]


def test_what_cannot_wait_is_said():
    for k, word in (("facial_canal", "скорую"), ("phrenic", "скорую"), ("pudendal", "Ждать, пока появятся все признаки, нельзя"), ("femoral_groin", "разжижающих кровь"), ("fibular_knee", "напряжена"), ("sciatic_buttock", "напряжена")):
        assert word in js("return S.spotRead(d.B,d.v,d.G,{})", v=visit(id=k))["red"]


def test_the_words_of_a_kind_fit_the_nerve():
    for k, p in B["places"].items():
        for kind in B["kinds"]:
            r = js("return S.spotRead(d.B,d.v,d.G,{})", v=visit(id=k, kind=kind))
            t = (r["feels"] + " " + r["kindfeel"]).lower()
            if p["fibres"] == "sense":
                assert "мышца" not in r["kindfeel"].lower() and "игла" not in r["enmg"].lower(), (k, kind)
            if p["fibres"] == "move":
                assert "онемени" not in r["kindfeel"].lower() and "покалыв" not in t, (k, kind)
            assert ("выше этого места нерв обычно не раздражают" in r["enmg"].lower()) == (not p["above"]), k
    assert {k for k, p in B["places"].items() if p["fibres"] == "sense"} == {"lateral_cutaneous"}
    assert not any(B["places"][k]["above"] for k in ("facial_canal", "sciatic_buttock", "phrenic", "pudendal", "superior_gluteal"))
    assert "перерыв волокон" in B["kinds"]["block"][2]


def test_visits_are_compared_and_nothing_is_foretold():
    a, b = visit(kind="none", force="1", numb="full"), visit(d="2027-03-02", kind="block", force="3", numb="part")
    c = lambda x, y: js("return S.spotCompare(d.B,d.x,d.y)", x=x, y=y)  # noqa: E731
    up, down = c(a, b), c(b, a)
    assert up[0] == "Сила выросла: было 1, стало 3." and "Чувство лучше" in up[1] and "было «сигнал не проходит совсем»" in up[2]
    assert "не откладывая" in down[0] and "хуже" in down[1] and c(a, a)[0] == "Сила прежняя: 1."
    assert "нечего" in c(visit(), a)[0]
    assert all("не откладывая" in x for x in down) and not any("не откладывая" in x for x in up)
    text = json.dumps(B, ensure_ascii=False).lower() + " ".join(up + down).lower()
    for word in ("восстановится", "пройдёт", "лечат", "лечение", "операци", "таблетк", "прогноз"):
        assert word not in text.replace("укол, операция", "").replace("операция, травма", ""), word


def test_a_file_is_not_trusted():
    bad = [visit(), visit(d="2027-02-30"), visit(id="__proto__"), visit(id="constructor"), visit(side="M"), visit(kind="toString", force=3, numb="x", note=5), None, 7, visit(note="<img src=x onerror=alert(1)>" + "я" * 300)]
    r = js("return S.spotClean(d.B,d.l)", l=bad)
    assert len(r["list"]) == 3 and r["skipped"] == 10 and max(len(v["note"]) for v in r["list"]) == 200
    assert r["list"][1] == visit()
    assert js("return [S.spotClean(d.B,undefined),S.spotClean(d.B,{a:1})]") == [{"list": [], "skipped": 0}, {"list": [], "skipped": 1}]
    assert len(js("return S.spotClean(d.B,d.l)", l=[visit()] * 99)["list"]) == 60


def test_the_sheet_keeps_places_apart_and_days_in_order():
    l = [visit(d="2027-03-02", force="4"), visit(d="2027-01-02", force="2"), visit(side="R"), visit(id="axillary")]
    s = js("return S.spotSum(d.B,d.l)", l=l)
    assert len(s) == 3 and [r["day"] for r in s[0]["rows"]] == ["02.01.2027", "02.03.2027"] and s[0]["change"][0].startswith("Сила выросла")
    assert s[1]["rows"][0]["text"] == "место отмечено" and s[1]["change"] == []


SHEET = """const p=process.argv[1]+'/nerve_',X=require(p+'exam.js'),N=require(p+'enmg.js'),A=require(p+'ear.js'),V=require(p+'auto.js'),W=require(p+'whole.js'),Q=require(p+'event.js'),P=require(p+'spot.js'),S=require(p+'sum.js'),d=JSON.parse(require('fs').readFileSync(0)),
B={exam:d.E,enmg:d.G,ear:d.A,veg:d.V,event:d.Q,event_kid:d.K,spot:d.B},F={rank:X.rank,urgent:X.urgent,quiet:X.quiet,enmgRead:N.enmgRead,earRead:A.earRead,autoRead:V.autoRead,wholeRead:W.wholeRead,eventRead:Q.eventRead,kidRead:Q.kidRead,spotSum:P.spotSum};
console.log(JSON.stringify(d.asks.map(a=>({sum:S.sumRead(d.D,B,a,F),back:S.personRead(d.D,B,a.text||S.personPack(a))}))))"""


def sheet(*asks):
    import nerve_auto
    import nerve_ear
    import nerve_event
    import nerve_event_kid
    import nerve_whole
    from build_nerve_page import exam_data

    r = subprocess.run(["node", "-e", SHEET, str(ROOT / "scripts")], capture_output=True, text=True,
                       input=json.dumps({"B": B, "G": enmg.data(), "D": nerve_whole.data(), "E": exam_data(), "A": nerve_ear.data(), "V": nerve_auto.data(), "Q": nerve_event.data(), "K": nerve_event_kid.data(), "asks": list(asks)}))
    assert r.returncode == 0, r.stderr[-700:]
    return json.loads(r.stdout)


def test_a_marked_place_never_lets_the_sheet_say_all_is_well():
    calm, marked = sheet({"enmg": enmg.presets()["ok"]["v"]}, {"enmg": enmg.presets()["ok"]["v"], "spots": [visit()]})
    assert calm["sum"]["calm"] and not marked["sum"]["calm"] and len(marked["sum"]["spots"]) == 1
    for k, p in B["places"].items():
        s = sheet({"spots": [visit(id=k, force="5", numb="no")]})[0]["sum"]
        assert not s["calm"] and not s["empty"] and (not p["red"] or p["red"] in s["urgent"]), k


def test_the_file_of_a_person_keeps_the_visits():
    l = [visit(kind="none", force="0", numb="full", note="после <b>травмы</b>"), visit(d="2027-02-02", kind="block", force="3")]
    good, bad = sheet({"spots": l}, {"text": json.dumps({"kind": "nerve_person", "version": 1, "spots": [visit(id="constructor"), visit()]})})
    assert good["back"]["state"]["spots"] == l and good["back"]["skipped"] == 0
    assert bad["back"]["state"]["spots"] == [visit()] and bad["back"]["skipped"] == 1


def test_the_page_offers_every_place_without_a_mouse():
    s = (ROOT / "docs/nerve_path.html").read_text(encoding="utf-8")
    assert '<label for="sp_place">' in s and all(f'"{k}":{{"nerve"' in s for k in B["places"]) and "сначала скорая" in s[s.index('id="t_spot"'):s.index('id="sp_form"')]
