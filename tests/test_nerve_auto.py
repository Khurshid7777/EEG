"""Increment 214: pulse, pressure and sweat. The teaching pictures were written before the rules."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_auto as auto  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
RUN = "const N=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(d.asks.map(v=>{const r=N.autoRead(d.D,v);return {...r,ids:r.places.map(p=>p.id),all:r.notes.join(' ')}})))"
OK = auto.HEALTHY


def many(*asks):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts/nerve_auto.js")], capture_output=True, text=True, input=json.dumps({"D": auto.data(), "asks": asks}))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


def one(**k):
    return many({**OK, **k})[0]


def test_healthy_is_normal_and_does_not_clear_small_fibres():
    r = one()
    assert r["ids"] == [] and r["normal"] and "не исключает" in r["all"] and not r["urgent"]


def test_examples_give_what_they_say():
    P = auto.presets()
    for (k, p), r in zip(P.items(), many(*[p["v"] for p in P.values()])):
        assert r["ids"] == p["is"] and bool(r["urgent"]) == bool(p.get("urgent")), (k, r["ids"], r["urgent"], r["all"])


def test_fall_of_pressure_needs_twenty_or_ten():
    a, b, c = many({**OK, "s1": 101, "s3": 101}, {**OK, "s1": 100, "s3": 100}, {**OK, "d1": 65, "d3": 65})
    assert a["ids"] == [] and b["ids"] and c["ids"] == ["drop"]


def test_high_pressure_lying_moves_the_limit():
    assert one(s0=165, d0=92, s1=140, s3=140, d1=88, d3=88)["ids"] == []
    assert one(s0=165, d0=92, s1=134, s3=134, d1=88, d3=88)["ids"]


def test_pulse_tells_nerves_from_lost_fluid():
    nerve, fluid = many({**OK, "s1": 85, "s3": 80, "h1": 72, "h3": 74}, {**OK, "s1": 85, "s3": 80, "h1": 95, "h3": 100})
    assert nerve["ids"] == ["release"] and fluid["ids"] == ["fluid"]


def test_pills_and_rhythm_take_away_certainty():
    low = {**OK, "s1": 85, "s3": 80, "h1": 72, "h3": 74, "ei": 1.01, "vr": 1.05}
    sure, pills, af, unknown = many(low, {**low, "pills": "yes"}, {**low, "rhythm": "no"}, {k: v for k, v in low.items() if k not in ("pills", "rhythm")})
    assert sure["places"][0]["sure"] and not pills["places"][0]["sure"] and not unknown["places"][0]["sure"]
    assert af["ids"] == ["drop"] and "ритм" in af["all"]


def test_early_dip_that_returns_is_not_a_disease():
    r = one(s1=92, d1=66, s3=118, h1=84)
    assert r["ids"] == [] and "вернулось" in r["all"]


def test_late_fall():
    assert one(s1=116, s3=112, s10=92, d10=70, h10=74)["ids"] == ["late"]


def test_racing_pulse_by_age_and_not_with_a_fall():
    k = {"h1": 100, "h3": 98, "h10": 99}
    adult, teen, teen2, child = many({**OK, **k}, {**OK, **k, "age": 16}, {**OK, "h1": 110, "h3": 110, "h10": 110, "age": 16}, {**OK, "h1": 110, "h3": 110, "age": 9})
    assert adult["ids"] == ["race"] and teen["ids"] == [] and teen2["ids"] == ["race"] and child["ids"] == []
    assert "race" not in one(**k, s1=90, s3=90)["ids"] and one(**k, dry="yes")["places"][0]["sure"] is False


def test_breathing_norms_follow_age_and_sex():
    assert one(age=25, ei=1.15, vr=1.9)["ids"] == ["vagal"] and one(age=75, ei=1.15, vr=1.9)["ids"] == []
    r = one(age=25, ei=1.15, vr=1.9)
    assert not r["places"][0]["sure"] and one(age=25, ei=1.10, vr=1.2)["places"][0]["sure"]
    no_age, kid = many({k: v for k, v in {**OK, "ei": 1.01}.items() if k != "age"}, {**OK, "age": 12, "ei": 1.01})
    assert no_age["ids"] == [] and kid["ids"] == [] and "возраст" in no_age["all"].lower()


def test_sweat_of_both_feet_and_of_one():
    both, one_foot, hands = many({**OK, "foot|L": 45, "foot|R": 48}, {**OK, "foot|L": 45}, {**OK, "hand|L": 45, "hand|R": 45})
    assert both["ids"] == ["sweat"] and one_foot["ids"] == [] and "одной" in one_foot["all"] and hands["ids"] == ["sweat"] and not hands["places"][0]["sure"]


def test_several_nerves_together_come_first():
    r = one(s1=85, s3=80, h1=72, h3=74, ei=1.01, vr=1.05, **{"foot|L": 40, "foot|R": 42})
    assert r["ids"] == ["wide", "release", "vagal", "sweat"] and r["places"][0]["sure"]


def test_dangerous_faint_is_urgent_whatever_the_numbers():
    a, b, c = many({**OK, "faint": "bad"}, {"faint": "bad"}, {**OK, "faint": "stand"})
    assert a["urgent"] and b["urgent"] and "скор" in a["urgent"][0] and not c["urgent"]
    assert one(bleed="yes")["urgent"]


def test_wrong_numbers_are_not_read():
    r = one(s3=60, d3=80)
    assert r["ids"] == [] and not r["normal"] and "проверьте" in r["all"].lower()


def test_half_of_the_measurements_gives_no_calm():
    r = many({"age": 50, "s0": 120, "d0": 76, "h0": 66}, {"age": 50, "s0": 120, "d0": 76, "h0": 66, "s1": 118, "d1": 78, "h1": 74})
    assert not r[0]["normal"] and not r[1]["normal"] and "3-й минуте" in r[1]["all"]


def test_every_rule_names_its_source_and_norms_fall_with_age():
    assert len(auto.CRITERIA) >= 10 and all(c["source"] and c["trust"] in ("статья", "пересказ", "проверить") and (c["url"].startswith("https://") or c["trust"] == "проверить") for c in auto.CRITERIA)
    for s in "MF":
        for k in ("ei", "vr"):
            v = auto.LIMITS[s][k]
            assert len(v) == 6 and v[0] > v[-1] > 1


def test_standing_record_is_a_group_mean_only():
    r = json.loads((ROOT / "scripts/nerve_stand_samples.json").read_text())
    assert r["people"] == 10 and len(r["hr"]) == len(r["sbp"]) == 151 and set(r) == {"from", "people", "stands", "hr", "sbp", "dbp"}
    assert min(r["sbp"][30:50]) < r["sbp"][10] - 10 and abs(r["sbp"][-1] - r["sbp"][10]) < 10


def test_whole_page_joins_sweat_with_the_feet():
    from test_nerve_whole import P, many as whole

    r = whole(P["small"])[0]
    assert r["places"][0]["id"] == "small" and {"exam", "veg"} <= set(r["places"][0]["by"]) and "nerves" in r["places"][0]["open"]


def test_examination_knows_small_fibres():
    from test_nerve_safety import bad, many as exam, two

    a, b, c, d = exam({**two("bad", "s_sole"), **two("ok", "r_ankle", "vibration")}, {**two("bad", "s_sole"), **two("low", "r_ankle")}, {**two("bad", "s_sole", "foot_down"), **two("ok", "r_ankle")}, {**two("bad", "s_sole"), **bad("saddle")})
    assert a["ids"][0] == "small" and "small" not in b["ids"][:1] and "small" not in c["ids"][:1] and d["ids"][0] == "cauda" and not a["u"] and d["u"]


# ---- found by an independent reviewer: «в норме» was given too easily
def P3(l, one_, three, ten=None, **k):
    v = {**OK, **dict(zip(("s0", "d0", "h0"), l)), **dict(zip(("s1", "d1", "h1"), one_)), **dict(zip(("s3", "d3", "h3"), three)), **(dict(zip(("s10", "d10", "h10"), ten)) if ten else {}), **k}
    return {a: b for a, b in v.items() if b is not None}


def test_dangerous_numbers_themselves_are_urgent():
    shock, high, slow, fast, flat, only = many(P3((70, 40, 140), (68, 40, 142), (68, 40, 142)), P3((230, 130, 80), (228, 128, 85), (226, 128, 86)), P3((130, 75, 30), (128, 76, 32), (128, 76, 33)),
                                               P3((120, 76, 170), (118, 76, 172), (118, 76, 174)), P3((120, 75, 70), (60, 35, 72), (55, 30, 74)), {"s0": 70, "d0": 40, "h0": 140})
    for r in (shock, high, slow, fast, flat, only):
        assert r["urgent"] and not r["normal"], r
    assert "уложить" in " ".join(flat["urgent"])
    r = many(P3((130, 75, 32), (100, 60, 33), (98, 58, 33)))[0]
    assert r["ids"][0] == "release" and not r["places"][0]["sure"]


def test_what_takes_the_word_normal_away():
    cases = [P3((130, 76, 80), (126, 76, 120), (126, 76, 125), rhythm="no", ei=None, vr=None), P3((130, 76, 70), (95, 60, 72), (None, 70, 72)), P3((120, 76, 66), (None, None, None), (None, 79, 77)),
             P3((130, 76, 70), (85, 50, 72), (112, 70, 74), faint="stand"), P3((120, 76, 66), (118, 78, 76), (118, 78, 76), faint="stand"), P3((160, 85, 70), (138, 80, 72), (135, 78, 72)),
             P3((110, 70, 60), (110, 72, 85), (110, 72, 88), pills="yes", age=25, ei=1.4)]
    words = ["ритм", "3-й минуте", "3-й минуте", "обморок", "обморок", "погранич", "скрыть"]
    for v, w, r in zip(cases, words, many(*cases)):
        assert not r["normal"] and w in r["all"].lower(), (v, r["all"])


def test_late_fall_is_seen_after_an_early_dip_and_needs_the_third_minute():
    a, b = many(P3((130, 76, 70), (104, 64, 74), (124, 74, 75), (95, 60, 76)), P3((130, 76, 70), (None, None, None), (None, None, None), (95, 60, 74)))
    assert a["ids"] == ["late"] and b["ids"] == ["drop"]


def test_racing_pulse_after_an_early_dip():
    assert many(P3((115, 75, 70), (94, 68, 112), (110, 75, 115), (110, 75, 118), age=25, ei=1.4))[0]["ids"] == ["race"]


def test_small_wrong_statements():
    af, pills, foot, kid = many(auto.presets()["rhythm"]["v"], P3((130, 76, 70), (95, 60, 72), (94, 60, 73), pills="yes"), {"foot|L": 30}, P3((110, 70, 80), (80, 55, 84), (76, 52, 85), age=8, ei=None, vr=None))
    assert af["cells"].get("ratio") is None
    assert "Не указан" not in pills["all"] and "таблет" in pills["all"].lower()
    assert "не измерена" in foot["all"] and "с одной стороны" not in foot["all"]
    assert kid["ids"] == ["release"] and not kid["places"][0]["sure"]


def test_state_of_the_person_is_asked():
    """Three urgent people of the first blind set (docs/increment215_protocol.md) were passed in silence."""
    ill, calm, preg, notpreg, dry, race = many({**OK, "ill": "yes"}, {**OK, "ill": "no"}, {**OK, "sex": "F", "age": 33, "preg": "yes", "s0": 144, "d0": 88, "s3": 142, "d3": 88}, {**OK, "s0": 144, "d0": 88, "s3": 142, "d3": 88},
                                              P3((104, 63, 118), (82, 50, 143), (None, None, None), dry="yes", age=17, ei=None, vr=None), P3((112, 70, 80), (112, 74, 134), (110, 74, 136), age=24, ei=1.4))
    assert ill["urgent"] and not ill["normal"] and calm["normal"] and not calm["urgent"]
    assert preg["urgent"] and not preg["normal"] and not notpreg["urgent"]
    assert dry["urgent"] and race["ids"] == ["race"] and not race["urgent"]
    assert many({"ill": "yes"})[0]["urgent"]


def test_no_calm_until_the_state_is_asked():
    r = many({k: v for k, v in {**OK, "ill": "no"}.items() if k != "ill"}, {**OK, "ill": "no"})
    assert not r[0]["normal"] and "как человек чувствует себя сейчас" in r[0]["all"] and r[1]["normal"]


def test_blind_sets_stay_as_measured():
    """Written by models that did not see the rules (docs/increment215_report.md)."""
    for n, missed, extra in ((1, 2, 3), (2, 0, 2)):
        p = subprocess.run([sys.executable, str(ROOT / "scripts/assess_auto_panel.py"), str(ROOT / f"scripts/nerve_auto_cases{n}.json")], capture_output=True, text=True, check=True)
        assert p.stdout.startswith(f"срочных поймано {20 - missed} из 20; лишних {extra} из 40; ложное «в норме» 0;"), p.stdout[:120]
