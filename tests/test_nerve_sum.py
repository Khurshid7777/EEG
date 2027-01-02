"""Increment 217: the sheet about one person. Nothing that was entered may be lost in silence (docs/increment217_protocol.md)."""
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
RUN = """const p=process.argv[1]+'/nerve_',X=require(p+'exam.js'),N=require(p+'enmg.js'),A=require(p+'ear.js'),V=require(p+'auto.js'),W=require(p+'whole.js'),S=require(p+'sum.js'),d=JSON.parse(require('fs').readFileSync(0));
console.log(JSON.stringify(d.asks.map(a=>S.sumRead(d.D,{exam:d.E,enmg:d.N,ear:d.A,veg:d.V},a,{rank:X.rank,urgent:X.urgent,quiet:X.quiet,enmgRead:N.enmgRead,earRead:A.earRead,autoRead:V.autoRead,wholeRead:W.wholeRead}))))"""
P = whole.people()


def many(*asks):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], capture_output=True, text=True, input=json.dumps({"D": whole.data(), "E": exam_data(), "N": enmg.data(), "A": ear.data(), "V": auto.data(), "asks": asks}))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


def entered(a):
    eeg = {("eeg", "kind")} if a.get("eeg", {}).get("kind") else set()
    return {("exam", k) for k in a.get("marks", {})} | {(t, k) for t in ("enmg", "ear", "veg") for k in a.get(t) or {}} | eeg


def test_nothing_entered_is_lost():
    asks = [*P.values(), *[{"enmg": p["v"]} for p in enmg.presets().values()], *[{"ear": p["v"]} for p in ear.presets().values()], *[{"veg": p["v"]} for p in auto.presets().values()]]
    for n in (1, 2):
        asks += [{"enmg": c["v"]} for c in json.loads((ROOT / f"scripts/nerve_enmg_cases{n}.json").read_text())] + [{"veg": c["v"]} for c in json.loads((ROOT / f"scripts/nerve_auto_cases{n}.json").read_text())] + [{"marks": c["marks"]} for c in json.loads((ROOT / f"scripts/nerve_urgent_cases{n}.json").read_text())]
    assert len(asks) > 380
    for a, r in zip(asks, many(*asks)):
        keys = [(x["test"], x["key"]) for x in r["rows"]]
        assert len(keys) == len(set(keys)) and set(keys) == entered(a), set(keys) ^ entered(a)
        assert all(x["name"] and str(x["value"]) not in ("", "undefined", "null") and "undefined" not in x["name"] + str(x["value"]) for x in r["rows"]), r["rows"]
        assert all(x["why"] for x in r["rows"] if x["state"] == "skip")


def test_state_of_a_row_follows_the_section():
    r = many({"marks": {"foot_up|L": "bad", "r_ankle|L": "ok", "sudden|M": "bad"}, "enmg": enmg.presets()["wrist"]["v"], "veg": auto.presets()["release"]["v"], "ear": ear.presets()["upper"]["v"], "eeg": {"kind": "slow", "area": "temporal", "side": "L"}})[0]
    s = {(x["test"], x["key"]): x for x in r["rows"]}
    assert s["exam", "foot_up|L"]["state"] == "bad" and s["exam", "r_ankle|L"]["state"] == "ok" and s["enmg", "median.dml|R"]["state"] == "bad" and "4,4" in s["enmg", "median.dml|R"]["norm"]
    assert s["veg", "s3"]["state"] == "bad" and s["veg", "s0"]["state"] == "ok" and s["ear", "v|L"]["state"] == "bad" and s["eeg", "kind"]["state"] == "bad" and "висок" in s["eeg", "kind"]["value"]


def test_urgent_first_and_from_every_section():
    r = many({"marks": {"saddle|M": "bad"}, "veg": {"ill": "yes"}, "enmg": {"rising": "yes"}})[0]
    assert len(r["urgent"]) >= 3 and not r["calm"]


def test_calm_is_rare():
    ok = {"marks": {"foot_up|L": "ok", "foot_up|R": "ok"}, "enmg": enmg.HEALTHY}
    a, b, c, d = many(ok, {**ok, "enmg": {**enmg.HEALTHY, "median.cv|L": 40, "temp_hand": 28}}, {**ok, "veg": {k: v for k, v in auto.HEALTHY.items() if k != "ill"}}, {})
    assert a["calm"] and not b["calm"] and not c["calm"] and not d["calm"] and d["empty"] and not d["rows"]


def test_teaching_picture_is_called_so_and_missing_is_named():
    a, b = many({"marks": {"foot_up|L": "bad"}, "from": "закрылась артерия: передняя"}, {"marks": {"foot_up|L": "bad"}})
    assert "учебн" in a["source"] and not b["source"] and b["next"]


def test_page_opens_with_the_question_and_can_start_anew():
    page = (ROOT / "scripts/nerve_page.html").read_text(encoding="utf-8")
    ui = (ROOT / "scripts/nerve_sum_ui.js").read_text(encoding="utf-8")
    assert "tab='start'" in page and "Что у вас есть?" in page and "Начать нового человека" in page
    for k in ("nerve_exam", "nerve_enmg", "nerve_ear", "nerve_auto", "nerve_whole_eeg", "nerve_skin"):
        assert f"'{k}'" in ui, k
    assert "confirm(" in ui and "localStorage" not in ui.split("code")[1][:80]


def test_every_deviation_says_what_it_was_compared_with_and_names_keep_their_letters():
    r = many({"enmg": enmg.presets()["knee"]["v"]}, {"enmg": enmg.presets()["scatter"]["v"]}, {"enmg": enmg.presets()["elbow"]["v"]})
    for x in r:
        assert all(y["norm"] for y in x["rows"] if y["test"] == "enmg" and y["state"] == "bad" and "нерв" in y["name"]), [y for y in x["rows"] if y["state"] == "bad"]
        assert not any("f-волна" in y["name"] for y in x["rows"]) and any("F-волна" in y["name"] for y in x["rows"])


def test_a_value_without_judgement_is_not_called_normal():
    a, b = many({"enmg": {**enmg.HEALTHY, "fibular.cve|R": 28, "temp_foot": 28}}, {"enmg": {"median.ampp|L": 3}})
    assert next(x for x in a[
        "rows"] if x["key"] == "fibular.cve|R")["state"] == "skip"
    assert b["rows"][0]["state"] == "info"


# ---- increment 219: the sheet goes into a file and comes back
PACK = """const S=require(process.argv[1]+'/nerve_sum.js'),d=JSON.parse(require('fs').readFileSync(0)),B={exam:d.E,enmg:d.N,ear:d.A,veg:d.V};
console.log(JSON.stringify(d.asks.map(a=>a.text!==undefined?S.personRead(d.D,B,a.text):S.personRead(d.D,B,S.personPack(a)))))"""


def back(*asks):
    p = subprocess.run(["node", "-e", PACK, str(ROOT / "scripts")], capture_output=True, text=True, input=json.dumps({"D": whole.data(), "E": exam_data(), "N": enmg.data(), "A": ear.data(), "V": auto.data(), "asks": asks}))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


def test_a_person_comes_back_exactly():
    asks = [*P.values(), *[{"enmg": p["v"]} for p in enmg.presets().values()], *[{"ear": p["v"]} for p in ear.presets().values()], *[{"veg": p["v"]} for p in auto.presets().values()]]
    asks += [{"enmg": c["v"]} for c in json.loads((ROOT / "scripts/nerve_enmg_cases2.json").read_text())] + [{"ear": c["v"]} for c in json.loads((ROOT / "scripts/nerve_ear_cases2.json").read_text())] + [{"veg": c["v"]} for c in json.loads((ROOT / "scripts/nerve_auto_cases2.json").read_text())]
    for a, r in zip(asks, back(*asks)):
        assert r["ok"] and r["skipped"] == 0 and all((r["state"][k] or {}) == (a.get(k) or {}) for k in ("marks", "enmg", "ear", "veg", "eeg")), a
    r = back({"marks": {"foot_up|L": "bad"}, "from": "закрылась артерия", "norm": "own", "own": {"median.dml": 4.1}})[0]["state"]
    assert r["from"] == "закрылась артерия" and r["norm"] == "own" and r["own"] == {"median.dml": 4.1}


def test_a_strange_file_is_refused_and_strange_values_are_left_out_aloud():
    good = {"kind": "nerve_person", "version": 1, "marks": {"foot_up|L": "bad", "foot_up|Q": "bad", "hack|L": "bad", "r_knee|L": "bad", "sudden|M": "low"}, "enmg": {"median.dml|L": 3.3, "median.dml|R": "<img>", "median.cv|L": 9999, "needle.biceps|L": "x", "__proto__": 1, "age": 50},
            "ear": {"i|L": 1.5, "sex": "X"}, "veg": {"s0": 120, "ill": "maybe"}, "eeg": {"kind": "slow", "area": "moon"}, "from": "<b>x</b>"}
    bad, empty, other, r, newer = back({"text": "не json"}, {"text": ""}, {"text": json.dumps({"kind": "nerve_exam", "marks": {}})}, {"text": json.dumps(good)}, {"text": json.dumps({**good, "version": 9})})
    assert not bad["ok"] and not empty["ok"] and not other["ok"] and not newer["ok"]
    s = r["state"]
    assert r["ok"] and s["marks"] == {"foot_up|L": "bad"} and s["enmg"] == {"median.dml|L": 3.3, "age": 50} and s["ear"] == {"i|L": 1.5} and s["veg"] == {"s0": 120} and r["skipped"] >= 9 and "<" not in s["from"]


def test_the_file_holds_no_name_and_no_code():
    ui = (ROOT / "scripts/nerve_sum_ui.js").read_text(encoding="utf-8")
    assert "personPack(" in ui and "sm_code" not in ui.split("personPack(")[1].split("\n")[0]


def test_a_bad_number_left_out_is_called_bad_on_the_sheet():
    """Increment 233: the printed sheet said only «temperature is not given»."""
    r = many({"enmg": {"median.dml|R": 5.4}})[0]
    row = next(x for x in r["rows"] if x["key"] == "median.dml|R")
    assert row["state"] == "skip" and "хуже нормы" in row["why"] and "температура" in row["why"] and "расстояния" in row["why"] and "4,4" in row["norm"] and not r["calm"]
    ui = (ROOT / "scripts/nerve_sum_ui.js").read_text(encoding="utf-8")
    assert "Это не значит, что всё в норме" in ui and "lshort(sown())" in ui
