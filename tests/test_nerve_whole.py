"""Increment 207: everything about one person on one page. The invented people and the expected answers were written before the rules."""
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
import nerve_whole as whole  # noqa: E402
from build_nerve_page import exam_data  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the rules of the page")
E = exam_data()
RUN = """const p=process.argv[1]+'/nerve_',X=require(p+'exam.js'),N=require(p+'enmg.js'),A=require(p+'ear.js'),V=require(p+'auto.js'),W=require(p+'whole.js'),d=JSON.parse(require('fs').readFileSync(0));
console.log(JSON.stringify(d.asks.map(a=>W.wholeRead(d.D,{exam:d.E,enmg:d.N,ear:d.A,veg:d.V},a,{rank:X.rank,urgent:X.urgent,enmgRead:N.enmgRead,earRead:A.earRead,autoRead:V.autoRead}))))"""


def many(*asks):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], capture_output=True, text=True, input=json.dumps({"D": whole.data(), "E": E, "N": enmg.data(), "A": ear.data(), "V": auto.data(), "asks": asks}))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


P = whole.people()


def test_every_person_gets_the_expected_answer():
    for (k, p), r in zip(P.items(), many(*P.values())):
        ids = [c["id"] for c in r["places"]]
        assert (ids[0] if ids else None) == p["main"], (k, ids)
        if ids:
            assert sorted(r["places"][0]["by"]) == sorted(p["by"]), (k, r["places"][0]["by"])
            assert sorted(r["places"][0]["against"]) == sorted(p.get("against", [])), (k, r["places"][0]["against"])
        assert bool(r["urgent"]) == bool(p.get("urgent")), (k, r["urgent"])
        assert r["apart"] == bool(p.get("apart")), (k, ids)
        if p.get("also"):
            assert p["also"] in ids


def test_urgent_texts_of_every_investigation_are_kept():
    r = many({"marks": {}, "ear": {**ear.HEALTHY, "sudden": "yes"}}, {"marks": {}, "enmg": {**enmg.HEALTHY, "rising": "yes"}}, {"marks": {"saddle|M": "bad"}}, {"marks": {}, "eeg": {"kind": "seizure", "area": "central", "side": "L"}})
    assert all(x["urgent"] for x in r)


def test_a_normal_test_that_does_not_look_there_is_never_an_argument():
    r = many({**P["wrist"], "eeg": {"kind": "ok"}, "ear": ear.HEALTHY})[0]
    top = r["places"][0]
    assert top["against"] == [] and "eeg" in top["blind"] and "ear" in top["blind"]
    s = many({**P["stroke"], "eeg": {"kind": "ok"}})[0]["places"][0]
    assert s["against"] == [] and "eeg" in s["open"]


def test_eeg_on_the_wrong_side_does_not_support():
    r = many({**P["stroke"], "eeg": {"kind": "slow", "area": "central", "side": "R"}})[0]
    assert r["places"][0]["id"] == "brain_hand|L" and r["places"][0]["by"] == ["exam"] and r["apart"]


def test_what_is_missing_is_named_and_what_is_done_is_not():
    r = many({"marks": P["wrist"]["marks"]}, P["wrist"], {"marks": P["stroke"]["marks"]})
    assert "Проведение по нервам" in r[0]["next"][0] and not any("Проведение" in x for x in r[1]["next"])
    assert "снимок" in r[2]["next"][0]


def test_nothing_entered_says_nothing():
    r = many({"marks": {}})[0]
    assert r["places"] == [] and r["done"] == [] and not r["calm"]


def test_all_normal_is_not_called_healthy():
    r = many(P["feet"])[0]
    assert r["calm"] and "здоров" in r["calm"] and "не значит" in r["calm"]


def test_no_verdict_of_one_test_is_shown_as_no_verdict():
    r = many({"marks": {}, "enmg": enmg.presets()["cold"]["v"]}, {"marks": {}, "ear": ear.presets()["cool"]["v"]})
    assert r[0]["tests"]["nerves"]["state"] == "unsure" and r[1]["tests"]["ear"]["state"] == "unsure" and not r[0]["calm"]


def test_diffuse_slowing_has_no_side():
    r = many({"marks": {}, "eeg": {"kind": "diffuse"}})[0]
    assert r["places"][0]["id"] == "eeg:diffuse" and "всей голове" in r["places"][0]["name"]


def test_no_diagnosis_and_no_treatment():
    t = json.dumps(whole.data(), ensure_ascii=False).lower()
    assert not any(w in t for w in ("назнач", " мг", "принимать", "лечен"))


def test_late_reflexes_are_never_called_normal():
    """Increment 234: one late blink answer or a lost H reflex names no place, and the page said «everything done is normal»."""
    for bad, k in (({"blink.r1|L": 14}, "ep"), ({"blink.r2|R": 0}, "ep"), ({"h|L": 0}, "nerves"), ({"h|R": 40}, "nerves"), ({"ssep_leg|L": "late"}, "ep")):
        r = many({"marks": {}, "enmg": {**enmg.HEALTHY, **bad}})[0]
        assert r["tests"][k]["state"] == "bad" and not r["calm"], bad
