"""Increment 201: nerve conduction, needle EMG and the other tests in one table. The teaching pictures were written before the rules."""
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

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
E = exam_data()
RUN = """const N=require(process.argv[1]),X=require(process.argv[2]),d=JSON.parse(require('fs').readFileSync(0));
console.log(JSON.stringify(d.asks.map(a=>{if(a.text!==undefined)return N.enmgParse(d.D,a.text);const r=N.enmgRead(d.D,d.E,a.v,a.norm||'preston',a.own);
 return {...r,ids:r.places.map(p=>p.id),match:N.enmgMatch(a.marks?X.rank(d.E,a.marks):[],r)}})))"""


def many(*asks):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts/nerve_enmg.js"), str(ROOT / "scripts/nerve_exam.js")], capture_output=True, text=True,
                       input=json.dumps({"D": enmg.data(), "E": E, "asks": asks}))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


def one(v, **k):
    return many({"v": v, **k})[0]


def healthy(**change):
    v = dict(enmg.HEALTHY)
    v.update({k.replace("__", "|").replace("_", "."): x for k, x in change.items()})
    return v


def put(v, **pairs):
    return {**v, **pairs}


def test_healthy_numbers_give_no_place():
    r = one(healthy())
    assert r["places"] == [] and r["enough"] and "не исключает" in " ".join(r["notes"])


def test_carpal_tunnel():
    r = one({**healthy(), "median.dml|R": 5.4, "median.scv|R": 38, "median.samp|R": 9})
    assert r["ids"] == ["median|R"] and "запяст" in r["places"][0]["name"]


def test_ulnar_nerve_at_the_elbow_needs_a_drop_against_the_forearm():
    r, slow, one_sign = many({"v": {**healthy(), "ulnar.cve|L": 36, "ulnar.ampe|L": 5.0}}, {"v": {**healthy(), "ulnar.cv|L": 50, "ulnar.cve|L": 48}}, {"v": {**healthy(), "ulnar.cve|L": 44}})
    assert r["ids"] == ["ulnar|L"] and "лок" in r["places"][0]["name"] and r["places"][0]["sure"]
    assert slow["ids"] == []
    assert one_sign["ids"] == ["ulnar|L"] and not one_sign["places"][0]["sure"]


def test_foot_drop_at_the_knee_and_from_the_root():
    knee = {**healthy(), "fibular.cve|R": 28, "fibular.ampe|R": 1.0}
    root = {**healthy(), "fibular.amp|R": 1.2, "fibular.ampp|R": 1.1, "needle.tibialis|R": "neuro", "needle.tibialis_post|R": "neuro", "needle.gluteus|R": "neuro", "needle.quadriceps|R": "ok", "needle.calf|R": "ok"}
    a, b = many({"v": knee}, {"v": root})
    assert a["ids"] == ["fibular|R"] and "колен" in a["places"][0]["name"]
    assert b["ids"][0] == "L5|R" and "fibular|R" not in b["ids"]


def test_axonal_polyneuropathy():
    v = {**healthy(), **{f"sural.samp|{s}": 0 for s in "LR"}, **{f"fibular.amp|{s}": .9 for s in "LR"}, **{f"fibular.ampp|{s}": .8 for s in "LR"}, **{f"tibial.amp|{s}": 2.1 for s in "LR"}, **{f"tibial.ampp|{s}": 1.9 for s in "LR"}, **{f"fibular.cv|{s}": 39 for s in "LR"}, **{f"fibular.cve|{s}": 38 for s in "LR"}, **{f"fibular.ampe|{s}": .8 for s in "LR"}}
    r = one(v)
    assert r["ids"][0] == "poly" and "волокн" in r["places"][0]["name"] and len(r["places"]) == 1


def test_damaged_sheath_of_many_nerves_and_urgency():
    v = {**healthy(), **{f"{n}.cv|{s}": c for n, c in (("median", 30), ("ulnar", 29), ("tibial", 25), ("fibular", 24)) for s in "LR"}, "ulnar.ampp|L": 3.0, "ulnar.cve|L": 28, "ulnar.cve|R": 28, "fibular.cve|L": 23, "fibular.cve|R": 23, "ulnar.ampe|L": 2.9}
    a, b = many({"v": v}, {"v": {**v, "rising": "yes"}})
    assert a["ids"][0] == "sheath" and not a["urgent"] and "ulnar|L" not in a["ids"]
    assert b["urgent"] and "дыхан" in b["urgent"][0]
    c = one({**healthy(), "rising": "yes"})
    assert c["urgent"], "a normal study in the first days must not calm down"


def test_cold_or_unknown_temperature_gives_no_slowing():
    v = {**healthy(), "median.dml|R": 5.4, "median.scv|R": 38}
    for change in ({"temp_hand": 27}, {"temp_hand": ""}, {"dist": ""}):
        r = one({**v, **change})
        assert (r["ids"] == [] if change != {"dist": ""} else True), change
        assert any("температур" in n or "расстояни" in n or "Согре" in n for n in r["notes"]), change
    assert one({**v, "median.scv|R": 56, "dist": ""})["ids"] == []


def test_numbers_left_out_are_not_called_normal():
    r = one({**enmg.presets()["cold"]["v"]})
    said = " ".join(r["notes"])
    assert r["skipped"] and "в норме" not in said and "Согрейте" in said


def test_children_and_too_few_numbers_get_no_verdict():
    kid, few = many({"v": {**healthy(), "age": 9, "median.dml|R": 5.4}}, {"v": {"age": 40, "temp_hand": 33, "dist": "yes", "median.dml|R": 5.4}})
    assert kid["places"] == [] and "взросл" in " ".join(kid["notes"])
    assert few["places"] == [] and not few["enough"]


def test_muscle_junction_and_motor_neuron():
    m = {**healthy(), **{f"needle.{k}|{s}": "myo" for k in ("deltoid", "iliopsoas") for s in "LR"}}
    n = {**healthy(), "median.amp|R": 1.5, "ulnar.amp|R": 2.0, "fibular.amp|L": .8, **{k: "neuro" for k in ("needle.deltoid|R", "needle.interossei|R", "needle.tibialis|L", "needle.quadriceps|L")}}
    a, b, c, d = many({"v": m}, {"v": {**healthy(), "rns.hand": 22}}, {"v": n}, {"v": {**healthy(), "rns.hand": 6}})
    assert a["ids"] == ["muscle"] and b["ids"] == ["junction"] and c["ids"][0] == "neuron" and d["ids"] == []


def test_evoked_potentials():
    a, b = many({"v": {**healthy(), "vep|R": "late"}}, {"v": {**healthy(), "ssep_hand|L": "neck"}})
    assert a["ids"] == ["optic|R"] and b["ids"] == ["cord"]


def test_block_is_not_read_from_the_tibial_nerve():
    """The far response of the tibial nerve is often much smaller in healthy people."""
    assert one({**healthy(), "tibial.ampp|L": 4.5, "tibial.ampp|R": 4.6})["ids"] == []


def test_agreement_with_the_examination():
    v = {**healthy(), "fibular.cve|R": 28, "fibular.ampe|R": 1.0}
    drop = {"foot_up|R": "bad", "toe_up|R": "bad", "s_foot_top|R": "bad", "foot_in|R": "ok", "hip_abd|R": "ok", "r_ankle|R": "ok"}
    brain = {"smile|R": "bad", "fing_ext|R": "bad", "r_biceps|R": "high", "sudden|M": "bad"}
    a, b, c, d = many({"v": v, "marks": drop}, {"v": v, "marks": {"fing_abd|L": "bad", "s_little|L": "bad"}}, {"v": healthy(), "marks": brain}, {"v": v})
    assert a["match"]["kind"] == "yes" and b["match"]["kind"] == "no" and c["match"]["kind"] == "fits" and d["match"]["kind"] == "none"


def test_presets_say_what_they_are_called():
    r = many(*[{"v": p["v"]} for p in enmg.presets().values()])
    for (k, p), x in zip(enmg.presets().items(), r):
        assert x["ids"][:len(p["is"])] == p["is"] and (p["is"] or not x["ids"]), (k, x["ids"])


def test_table_is_read_from_a_file():
    ok, bad = many({"text": "нерв;сторона;показатель;значение\r\nСрединный;правая;задержка;5,4\r\nЛоктевой;Л;скорость на локте;44\nИкроножный;R;амплитуда;нет\nТемпература кисти;;;33,1\n"},
                   {"text": "Иванов Иван;1970\nСрединный;правая;задержка;быстро\nСрединный;правая;скорость;5000\n"})
    assert ok["values"] == {"median.dml|R": 5.4, "ulnar.cve|L": 44, "sural.samp|R": 0, "temp_hand": 33.1} and ok["skipped"] == 0
    assert bad["values"] == {} and bad["skipped"] == 3 and "Иванов" not in json.dumps(bad, ensure_ascii=False)


def test_the_blank_table_can_be_read_back():
    lines = enmg.blank()
    filled = "\n".join([lines[0]] + [x + ("1" if "разница" in x else "40") for x in lines[1:]])
    r = many({"text": filled})[0]
    assert r["skipped"] == 0 and len(r["values"]) == len(lines) - 1


def test_own_norms_and_the_other_set():
    v = {**healthy(), "median.amp|R": 5.0, "median.ampp|R": 4.8}
    a, b, c = many({"v": v}, {"v": v, "norm": "dhaka"}, {"v": v, "norm": "own", "own": {"median.amp": 5.5}})
    st = lambda r: r["cells"]["median.amp|R"]["state"]  # noqa: E731
    assert (st(a), st(b), st(c)) == ("ok", "bad", "bad")


def test_texts_promise_nothing():
    d = json.dumps(enmg.data(), ensure_ascii=False).lower()
    assert not any(w in d for w in ("назнач", "иммуноглоб", "преднизол", " мг"))


def test_both_wrists_badly_pressed_are_not_a_disease_of_all_nerves():
    v = {**healthy(), **{f"median.dml|{s}": 7.2 for s in "LR"}, **{f"median.scv|{s}": 30 for s in "LR"}}
    assert sorted(one(v)["ids"]) == ["median|L", "median|R"]


def test_response_lost_on_the_way_in_two_nerves_with_normal_speed():
    v = {**healthy(), "ulnar.ampp|L": 4.0, "ulnar.ampe|L": 3.9, "fibular.ampp|R": 2.5, "fibular.ampe|R": 2.4}
    assert one(v)["ids"] == ["sheath"]


def test_healthy_muscles_choose_between_the_roots():
    v = {**healthy(), "needle.tibialis|L": "neuro", "needle.tibialis_post|L": "neuro", "needle.quadriceps|L": "ok", "needle.calf|L": "ok"}
    a, b = many({"v": v}, {"v": {k: x for k, x in v.items() if x != "ok"}})
    assert a["ids"] == ["L5|L"] and a["places"][0]["sure"]
    assert len(b["ids"]) > 1 and not any(p["sure"] for p in b["places"])


# ---- increment 202: more criteria
def test_fine_comparison_at_the_wrist_and_its_grade():
    fine, mild, mid, bad_ = many({"v": {**healthy(), "median.ring|R": .9, "median.palm|R": .7}}, {"v": {**healthy(), "median.ring|R": 1.1, "median.scv|R": 41}},
                                 {"v": {**healthy(), "median.scv|R": 38, "median.dml|R": 5.5}}, {"v": {**healthy(), "median.samp|R": 0, "median.scv|R": "", "median.slat|R": "", "median.dml|R": 7}})
    assert all(r["ids"] == ["median|R"] for r in (fine, mild, mid, bad_))
    grade = [next(p["grade"] for p in r["places"]) for r in (fine, mild, mid, bad_)]
    assert grade == ["минимальное", "лёгкое", "среднее", "тяжёлое"]
    assert one({**healthy(), "median.ring|R": .3, "median.palm|R": .2})["ids"] == []


def test_fine_comparison_holds_in_a_cold_hand():
    assert one({**healthy(), "temp_hand": 27, "median.ring|R": .9, "median.palm|R": .7})["ids"] == ["median|R"]


def test_long_and_scattered_response_means_the_sheath():
    a, b, c = many({"v": {**healthy(), "median.dur|L": 9, "ulnar.dur|L": 9.2}}, {"v": {**healthy(), "median.dur|L": 5.5, "median.durp|L": 8.5, "ulnar.dur|R": 5.5, "ulnar.durp|R": 8}}, {"v": {**healthy(), "tibial.dur|L": 6, "tibial.durp|L": 9, "tibial.dur|R": 6, "tibial.durp|R": 9}})
    assert a["ids"] == ["sheath"] and b["ids"] == ["sheath"] and c["ids"] == []


def test_skin_branch_tells_the_nerve_from_the_root():
    low = {"fibular.amp|R": 1.0, "fibular.ampp|R": .9, "fibular.ampe|R": .9}
    nerve, root = many({"v": {**healthy(), **low, "fibular.samp|R": 1.5}}, {"v": {**healthy(), **low}})
    assert nerve["ids"] == ["fibular|R"] and "L5|R" not in nerve["places"][0]["refs"]
    assert root["ids"] == ["fibular|R"] and "L5|R" in root["places"][0]["refs"]


def test_release_of_the_signal():
    v = {**healthy(), **{f"{n}.{m}|{s}": .9 for n, ms in (("median", ("amp", "ampp")), ("ulnar", ("amp", "ampp", "ampe"))) for m in ms for s in "LR"}, "rns.hand": 15}
    a, b = many({"v": {**v, "effort": 150}}, {"v": {**v, "effort": 20}})
    assert a["ids"] == ["release"] and a["places"][0]["sure"] and a["places"][0]["refs"] == ["junction", "muscle"]
    assert "junction" in b["ids"]


def test_blink_reflex_way_in_and_way_out():
    ok = {f"blink.{k}|{s}": x for k, x in (("r1", 10.5), ("r2", 32), ("r2o", 33)) for s in "LR"}
    way_in = {**ok, "blink.r1|R": 14, "blink.r2|R": 45, "blink.r2o|R": 46}
    way_out = {**ok, "blink.r1|R": 14, "blink.r2|R": 45, "blink.r2o|L": 46}
    a, b, c, d = many(*[{"v": {**healthy(), **x}} for x in (way_in, way_out, ok, {**ok, "blink.r1|L": 14})])
    assert a["ids"] == ["trigeminal|R"] and b["ids"] == ["facial|R"] and c["ids"] == [] and d["ids"] == ["pons|L"]


def test_more_needle_findings():
    fresh = {"needle.tibialis|R": "fresh", "needle.tibialis_post|R": "neuro", "needle.gluteus|R": "fresh", "needle.quadriceps|R": "ok", "needle.calf|R": "ok"}
    a, b, c, d = many({"v": {**healthy(), **fresh}}, {"v": {**healthy(), "needle.interossei|R": "myot", "needle.tibialis|L": "myot"}}, {"v": {**healthy(), **{f"needle.{m}|{s}": "fresh" for m in ("deltoid", "iliopsoas") for s in "LR"}}},
                      {"v": {**healthy(), "needle.calf|L": "fasc"}})
    assert a["ids"] == ["L5|R"] and b["ids"] == ["myotonia"]
    assert c["ids"][0] == "neuron" and not c["places"][0]["sure"] and "мышц" in " ".join(c["notes"]) and "воспален" in " ".join(c["notes"])
    assert d["ids"] == [] and "Подёргивания" in " ".join(d["notes"])


def test_hands_suffer_before_the_feet():
    v = {**healthy(), **{f"{n}.samp|{s}": 5 for n in ("median", "ulnar") for s in "LR"}}
    r = one(v)
    assert r["ids"][0] == "sparing" and "acute" in r["places"][0]["refs"] and not r["places"][0]["sure"]


def test_difference_between_the_sides_is_only_a_note():
    r = one({**healthy(), "tibial.amp|L": 5, "tibial.ampp|L": 4.5})
    assert r["ids"] == [] and "вдвое" in " ".join(r["notes"]) and "Измеренное в норме" not in " ".join(r["notes"])
    assert one({**healthy(), "h|L": 31.5, "h|R": 28})["ids"] == ["S1|L"]


def test_every_criterion_names_its_source():
    c = enmg.CRITERIA
    assert len(c) >= 20 and all(x["rule"] and x["source"] and x["trust"] in ("статья", "пересказ", "проверить") for x in c)


WAVES = """const W=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify({rows:d.asks.map(a=>W.enmgTraces(d.D,a[0],a[1],a[2])),train:W.enmgTrain(30),peak:Array.from({length:400},(_,i)=>W.enWave(i/20,3,10,5)),rest:['fresh','fasc','myot'].map(k=>Math.max(...W.enmgRest(k)))}))"""


def test_curves_are_drawn_from_the_numbers():
    v = {**healthy(), "ulnar.ampp|L": 3, "median.amp|R": 0, "median.ampp|R": 0}
    asks = [[v, "ulnar", "R"], [v, "ulnar", "L"], [v, "median", "R"], [{"median.amp|R": 5}, "median", "R"], [v, "sural", "L"]]
    p = subprocess.run(["node", "-e", WAVES, str(ROOT / "scripts/nerve_enmg_waves.js")], capture_output=True, text=True, input=json.dumps({"D": enmg.data(), "asks": asks}))
    assert p.returncode == 0, p.stderr[-600:]
    r = json.loads(p.stdout)
    a = {x["id"]: x for x in r["rows"][0]}
    assert a["near"]["on"] == 2.5 and a["far"]["on"] == pytest.approx(2.5 + 220 / 59) and a["over"]["on"] == pytest.approx(2.5 + 220 / 59 + 100 / 56) and a["f"]["on"] == 28
    assert next(x for x in r["rows"][1] if x["id"] == "far")["amp"] == 3
    assert all(x["amp"] == 0 for x in r["rows"][2] if x["id"] in ("near", "far")) and r["rows"][3] == [] and [x["id"] for x in r["rows"][4]] == ["sens"]
    assert min(r["train"]) == pytest.approx(.7) and r["train"].index(min(r["train"])) in (3, 4)
    assert max(r["peak"][:60]) == 0 and 8 < max(r["peak"]) < 12 and all(x > 50 for x in r["rest"])


def test_real_needle_recordings_name_their_origin():
    x = json.loads((ROOT / "scripts/nerve_enmg_samples.json").read_text())
    page = (ROOT / "docs/nerve_path.html").read_text(encoding="utf-8")
    assert set(x) == {"ok", "neuro", "myo"} and all(v["fs"] == 4000 for v in x.values())
    assert "physionet.org/content/emgdb" in page and "Attribution" in page and x["neuro"]["uv"][:60] in page


def test_a_deviation_without_a_place_is_never_called_normal():
    all_late = {f"blink.{k}|{s}": x for k, x in (("r1", 14), ("r2", 45), ("r2o", 46)) for s in "LR"}
    cases = [{"median.cv|R": 45}, {"tibial.dml|L": 6.4}, all_late, {"h|L": 0, "h|R": 0}, {"needle.biceps|R": "neuro"}, {"needle.biceps|R": "myo"}, {"needle.biceps|R": "fresh"}]
    for c, r in zip(cases, many(*[{"v": {**healthy(), **c}} for c in cases])):
        said = " ".join(r["notes"])
        assert r["ids"] == [] and "Измеренное в норме" not in said and "отклонени" in said, (c, r["ids"], said)
        assert r["odd"]
