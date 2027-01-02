"""Increment 226: one line from the muscle to the brain. The expected stations were written before the rules (docs/increment226_protocol.md)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_auto as auto  # noqa: E402
import nerve_ear as ear  # noqa: E402
import nerve_enmg as enmg  # noqa: E402
import nerve_line as line  # noqa: E402
import nerve_whole as whole  # noqa: E402
from build_nerve_page import exam_data  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
E = exam_data()
RUN = """const p=process.argv[1]+'/nerve_',X=require(p+'exam.js'),N=require(p+'enmg.js'),A=require(p+'ear.js'),V=require(p+'auto.js'),W=require(p+'whole.js'),L=require(p+'line.js'),d=JSON.parse(require('fs').readFileSync(0)),B={exam:d.E,enmg:d.N,ear:d.A,veg:d.V},F={rank:X.rank,urgent:X.urgent,enmgRead:N.enmgRead,earRead:A.earRead,autoRead:V.autoRead};
console.log(JSON.stringify(d.asks.map(([s,limb,side])=>{const w=W.wholeRead(d.W,B,s,F);return {...L.lineRead(d.L,B,s,w,limb,side,F),lead:w.places[0]||null,at:w.places[0]?L.lineStations(B.exam,w.places[0],limb,side):null,start:L.lineStart(d.L,B,s,w,F)}})))"""
P = {**whole.people(), **line.people()}


def many(*asks):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], capture_output=True, text=True, input=json.dumps({"W": whole.data(), "L": line.data(), "E": E, "N": enmg.data(), "A": ear.data(), "V": auto.data(), "asks": asks}))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


def row(r, k):
    return next((x for x in r["rows"] if x["k"] == k), None)


def test_every_person_meets_where_it_was_expected():
    assert set(line.EXPECTED) == set(P)
    for (k, (limb, side, want)), r in zip(line.EXPECTED.items(), many(*[(P[k], limb, side) for k, (limb, side, _) in line.EXPECTED.items()])):
        assert r["meet"] == want, (k, r["meet"], [(x["k"], x["bad"]) for x in r["rows"]])


def test_the_line_never_contradicts_the_first_place_in_silence():
    asks, names = [], []
    for limb in ("hand", "leg"):
        for side in "LR":
            for k, p in P.items():
                asks.append((p, limb, side)), names.append(k)
            for k, p in enmg.presets().items():
                asks.append(({"marks": {}, "enmg": p["v"]}, limb, side)), names.append("enmg:" + k)
    for k, a, r in zip(names, asks, many(*asks)):
        if r["at"] and r["meet"]:
            assert set(r["at"]) & set(r["meet"]) or r["clash"], (k, a[1:], r["at"], r["meet"])


def test_a_normal_result_never_removes_a_place():
    base, full = many((P["stroke"], "hand", "R"), ({**P["stroke"], "enmg": enmg.HEALTHY}, "hand", "R"))
    assert base["meet"] == full["meet"] == ["brain"] and row(full, "sens")["ok"] == ["nerve", "plexus"]


def test_no_study_paints_a_part_it_does_not_see():
    asks = [(p, limb, side) for p in P.values() for limb in ("hand", "leg") for side in "LR"]
    for r in many(*asks):
        for x in r["rows"]:
            sees = set(line.STUDIES[x["k"]]["sees"])
            assert set(x["ok"]) <= sees, x
            if x["k"] != "motor":                       # a weak answer of the muscle may come from far above the nerve
                assert set(x["bad"]) <= sees, x


def test_cold_hand_and_children_give_no_mark():
    cold, child = many(({"marks": {}, "enmg": enmg.presets()["cold"]["v"]}, "hand", "R"), ({"marks": {}, "enmg": {**enmg.presets()["wrist"]["v"], "age": 9}}, "hand", "R"))
    for r in (cold, child):
        assert r["meet"] == [] and all(not x["bad"] for x in r["rows"]) and row(r, "motor")["state"] == "unsure"


def test_eeg_paints_only_the_brain_and_only_the_right_side():
    here, other, far = many(*[({"marks": {}, "eeg": {"kind": "slow", "area": a, "side": s}}, "hand", "R") for a, s in (("central", "L"), ("central", "R"), ("temporal", "L"))])
    assert here["meet"] == ["brain"] and row(other, "eeg")["bad"] == [] and row(far, "eeg")["bad"] == [] and "не зона" in row(far, "eeg")["text"]


def test_pairs_say_what_neither_study_says_alone():
    numb, weak, stroke, icu = many((P["c6"], "hand", "R"), ({**P["foot"]}, "leg", "R"), ({**P["stroke"], "eeg": {"kind": "ok"}}, "hand", "R"), ({"marks": {}, "enmg": enmg.presets()["sheath"]["v"], "eeg": {"kind": "diffuse"}}, "leg", "L"))
    assert "above" in numb["pairs"] and "deep" in stroke["pairs"] and "diffuse" in icu["pairs"]
    needle = many(({**P["foot"], "enmg": {**enmg.HEALTHY, "needle.tibialis|R": "ok"}}, "leg", "R"))[0]
    assert "central" in needle["pairs"] and "central" not in weak["pairs"], "without the needle the muscle was not looked at"
    wrist = many((P["wrist"], "hand", "R"))[0]
    assert "above" not in wrist["pairs"]


def test_an_early_normal_result_is_not_taken_for_health():
    s = {"marks": {"foot_up|R": "bad", "sudden|M": "bad"}, "enmg": {**enmg.HEALTHY, "needle.tibialis|R": "ok"}}
    d3, d21, late, none = many(*[({**s, "line": {"since": x}}, "leg", "R") for x in ("d3", "d21", "late", "")])
    assert set(d3["early"]) == {"nerves", "needle"} and d21["early"] == ["needle"] and late["early"] == none["early"] == []


def test_it_names_what_else_sees_the_place():
    r = many(({"marks": P["c6"]["marks"]}, "hand", "R"))[0]
    assert "needle" in r["could"] and "eeg" not in r["could"] and "exam" not in r["could"]


def test_the_page_opens_on_the_limb_that_is_ill():
    a, b, neck, two = many((P["root"], "hand", "L"), (P["wrist"], "leg", "L"), (P["neck"], "leg", "L"), (P["two"], "leg", "L"))
    assert neck["start"] == two["start"] == ["hand", "R"], "where most investigations are abnormal"
    assert a["start"] == ["leg", "R"] and b["start"] == ["hand", "R"]


def test_no_diagnosis_no_treatment_and_sources_are_given():
    t = json.dumps(line.data(), ensure_ascii=False).lower()
    assert not any(w in t for w in ("назнач", " мг", "принимать", "лечен")) and len(line.SOURCES) >= 4
    for x in line.TIME.values():
        assert set(x["early"]) <= {k for k, _ in line.SINCE if k}


def test_the_line_is_saved_with_the_person_and_a_bad_file_is_not_trusted():
    run = """const S=require(process.argv[1]+'/nerve_sum.js'),d=JSON.parse(require('fs').readFileSync(0));const r=S.personRead(d.W,d.B,S.personPack({marks:{'foot_up|L':'bad'},line:d.line}));console.log(JSON.stringify(r))"""
    good = {"since": "d3", "tms|hand|R": "central"}
    p = subprocess.run(["node", "-e", run, str(ROOT / "scripts")], capture_output=True, text=True, input=json.dumps({"W": whole.data(), "B": {"exam": E, "enmg": enmg.data(), "ear": ear.data(), "veg": auto.data()}, "line": {**good, "tms|hand|Q": "ok", "since2": "d3", "tms|leg|L": "<img>"}}))
    assert p.returncode == 0, p.stderr[-500:]
    r = json.loads(p.stdout)
    assert r["state"]["line"] == good and r["skipped"] == 3


def test_the_first_blind_set_is_kept_with_its_result():
    """Increment 226: 20 of 24, the limit was 85 %. The rules of increment 227 give 22, but they were written after seeing this set."""
    from assess_nerve_line import count

    inside, wrong, _ = count(json.loads((ROOT / "scripts/nerve_line_cases1.json").read_text(encoding="utf-8")))
    assert (inside, wrong) == (22, 1)
    inside, wrong, rows = count(json.loads((ROOT / "scripts/nerve_line_cases2.json").read_text(encoding="utf-8")))
    assert (inside, wrong) == (23, 1) and all(len(x[2] or []) <= 2 for x in rows), "increment 227, counted once on the frozen rules"


def test_the_examination_hints_and_the_measurement_decides():
    """Increment 227."""
    two, wrist, only = many((P["two"], "hand", "R"), (P["wrist"], "hand", "R"), ({"marks": P["wrist"]["marks"]}, "hand", "R"))
    assert two["meet"] == ["nerve"] and two["clash"] == ["cord"] and not wrist["clash"] and only["alone"] and not wrist["alone"]
    s = {"marks": {}, "enmg": {**enmg.HEALTHY, "median.samp|R": 4, "rns.hand": 20}}
    assert many((s, "hand", "R"))[0]["meet"] is None, "two measurements that disagree"


def test_hidden_words_do_not_push_the_page_sideways():
    """The words for a screen reader are placed absolutely: without a positioned cell they widened the whole page."""
    assert ".ln td{position:relative" in (ROOT / "scripts/nerve_page.html").read_text(encoding="utf-8")


# ---- increment 229: sight and hearing; the expected stations are in docs/increment229_protocol.md
def test_sight_and_hearing_stand_on_their_own_line():
    EP = ear.presets()
    def side(k):
        r = many(({"marks": {}, "ear": EP[k]["v"]}, "ear", "L"), ({"marks": {}, "ear": EP[k]["v"]}, "ear", "R"))
        return sorted((x for x in r if x["red"]), key=lambda x: -x["red"])
    late = {"marks": {}, "enmg": {"vep|R": "late", "vep|L": "ok"}}
    field = {"marks": {"field|R": "bad", "sudden|M": "bad"}}
    occ = {**field, "eeg": {"kind": "slow", "area": "occipital", "side": "L"}}
    a, b, c, d, e, f = many((late, "eye", "R"), (late, "eye", "L"), (field, "eye", "L"), (occ, "eye", "R"), ({**field, "enmg": {"vep|R": "ok"}}, "eye", "R"), ({"marks": {}, "eeg": {"kind": "slow", "area": "temporal", "side": "L"}}, "ear", "R"))
    assert a["meet"] == ["eye", "optic"] and b["meet"] == [] and c["meet"] == ["tract", "vcortex"] and d["meet"] == ["vcortex"]
    assert e["meet"] == ["tract", "vcortex"] and "field" in e["pairs"] and not e["clash"] and f["meet"] == [] and not f["rows"]
    stem = many((P["stem"], "ear", "L"))[0]
    assert stem["meet"] == ["upper"] and stem["red"] == 2 and stem["start"] == ["ear", "L"]
    want = {"nerve": ["n8", "lower"], "upper": ["upper"], "ear": ["ear"], "silent": ["ear", "n8"]}
    for k, v in want.items():
        name = next(p for p in EP if many(({"marks": {}, "ear": EP[p]["v"]}, "ear", "R"))[0] is not None and any(x["text"] == k for x in ear_places(EP[p]["v"])))
        assert side(name)[0]["meet"] == v, (k, name)


def ear_places(v):
    run = "const A=require(process.argv[1]+'/nerve_ear.js'),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(A.earRead(d.D,d.v).places))"
    return json.loads(subprocess.run(["node", "-e", run, str(ROOT / "scripts")], capture_output=True, text=True, input=json.dumps({"D": ear.data(), "v": v})).stdout)


# ---- increment 233
def test_a_bad_number_that_was_not_counted_is_never_called_clean():
    """5.4 ms at the wrist without the temperature was left out, and the line said «no abnormality found»."""
    one = {"marks": {}, "enmg": {"median.dml|R": 5.4}}
    dist = {"marks": {}, "enmg": {**enmg.HEALTHY, "median.dml|R": 5.4, "dist": "no"}}
    kid = {"marks": {}, "enmg": {**enmg.presets()["wrist"]["v"], "age": 9}}
    ok, a, b, c = many(({"marks": {}, "enmg": enmg.HEALTHY}, "hand", "R"), (one, "hand", "R"), (dist, "hand", "R"), (kid, "hand", "R"))
    assert ok["open"] == [] and ok["why"] == []
    assert a["open"] == ["motor"] and set(a["why"]) == {"cold", "dist"} and "dist" in b["why"] and c["open"] and c["why"] == ["kid"]
    other = many((one, "leg", "R"))[0]
    assert other["open"] == []
    ui = (ROOT / "scripts/nerve_line_ui.js").read_text(encoding="utf-8")
    assert ui.index("r.open.length") < ui.index("На этой линии отклонений не найдено")


# ---- increment 234: false calm read from the screen
def test_the_line_opens_where_a_bad_number_was_left_out():
    """A bad number of the left leg, not counted: the line opened on the right arm and said «no abnormality found»."""
    a, b = many(({"marks": {}, "enmg": {"fibular.cv|L": 30}}, "hand", "R"), ({"marks": {}, "enmg": {**enmg.HEALTHY, "ulnar.dml|L": 6, "dist": "no"}}, "hand", "R"))
    assert a["start"] == ["leg", "L"] and b["start"] == ["hand", "L"]
