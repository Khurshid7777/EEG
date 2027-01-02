"""Increment 240: the section "What was it?" (docs/increment240_protocol.md)."""
import itertools
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_event as ev  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
RUN = "const E=require(process.argv[1]+'/nerve_event.js'),[D,l]=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(l.map(v=>E.eventRead(D,v))))"


def read(cases):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], input=json.dumps([ev.data(), cases]), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-600:]
    return json.loads(p.stdout)


def one(**v):
    return read([{"age": 40, **v}])[0]


ids = lambda r: [x["id"] for x in r["list"]]  # noqa: E731
GTC = {"now": "over", "aware": "no", "move": "stiff", "where": "all", "dur": "min", "signs": ["side"], "after": "fog"}
FAINT = {"now": "over", "aware": "no", "before": ["stand", "warm"], "move": "twitch", "dur": "sec", "signs": ["pale"], "after": "clear"}


def test_the_plain_pictures():
    assert ids(one(**GTC))[0] == "big" and ids(one(**FAINT))[0] == "faint"
    assert ids(one(**{**FAINT, "before": ["effort"], "body": ["heart"]}))[0] == "heart"
    assert ids(one(now="often", aware="yes", move="rhythm", where="hands", dur="always", when="hold", body=["family"]))[0] == "tremor"
    assert ids(one(now="often", aware="yes", move="rhythm", where="one", dur="always", when="any", turnoff="yes"))[0] == "func"
    assert ids(one(now="over", aware="no", before=["upset"], move="chaos", where="all", dur="long", signs=["shut"], after="clear", times="before"))[0] == "func"
    assert ids(one(aware="yes", body=["fever"], move="shiver", where="all", dur="long"))[0] == "chills"
    assert ids(one(aware="yes", move="beat", where="spread", dur="min", signs=["face"]))[0] == "focal"
    assert ids(one(age=70, aware="yes", before=["rose"], move="beat", where="one", dur="min"))[0] == "carotid"
    assert ids(one(**{**GTC, "body": ["alcohol"]}))[0] == "provoked" and ids(one(**{**GTC, "now": "series"}))[0] == "stuck"
    assert ids(one(now="often", aware="yes", move="jerk", dur="sec", body=["organ"]))[0] == "jerks"


@pytest.mark.parametrize("v", [
    {**GTC, "now": "still"}, {**GTC, "now": "series"}, {**GTC, "now": "dazed"}, {**GTC, "times": "first"}, {**GTC, "body": ["preg"]}, {**GTC, "body": ["sugar"]}, {**GTC, "body": ["head"]},
    {**GTC, "body": ["epi"], "dur": "long"}, {**FAINT, "before": ["effort"]}, {**FAINT, "before": ["chest"]}, {**FAINT, "body": ["heart"]}, {**FAINT, "after": "deficit"},
    {"aware": "yes", "before": ["rose"], "move": "beat", "where": "one"}, {"aware": "part", "body": ["fever"]}, {"body": ["fever", "neck"]}, {"move": "jerk", "body": ["arrest"]}, {"now": "dazed"}])
def test_what_cannot_wait_is_said_first(v):
    assert one(**v)["ambulance"], v


def test_an_ordinary_faint_and_an_old_tremor_need_no_ambulance():
    assert not one(**FAINT)["ambulance"]
    assert not one(now="often", times="before", aware="yes", move="rhythm", where="hands", dur="always", when="hold")["ambulance"]


def test_every_reason_is_an_answer_of_the_person():
    r = one(**{**GTC, "body": ["epi"]})
    top = r["list"][0]
    assert {"Прикушен бок языка", "Спутан или спал много минут"} <= set(top["pro"]) and top["tests"]
    said = {t for _, _, _, a in ev.QUESTIONS for _, t in a}
    for x in r["list"]:
        assert set(x["pro"]) | set(x["con"]) <= said | {"Возраст"}


def test_few_answers_give_no_names_and_no_calm():
    assert read([{}])[0]["list"] == [] and one(where="all")["list"] == []
    cases, keys = [], [(k, a) for k, _, m, l in ev.QUESTIONS for a in ([[x] for x, _ in l] if m else [x for x, _ in l])]
    cases = [dict([x]) for x in keys] + [dict([x, y]) for x, y in itertools.combinations(keys, 2) if x[0] != y[0]]
    assert len(cases) > 1200
    for v, r in zip(cases, read(cases)):
        t = json.dumps(r, ensure_ascii=False).lower()
        assert not re.search("ничего опасного|не приступ|норма|здоров|не опасно", t), v
        assert len(r["list"]) <= 3 and r["notes"]


def test_a_child_gets_no_names_but_the_urgent():
    r = one(**{**GTC, "age": 4, "now": "still"})
    assert r["list"] == [] and r["ambulance"] and any("18" in n for n in r["notes"])


def test_seizure_is_never_ruled_out_by_a_functional_or_a_faint():
    for v in (FAINT, dict(aware="no", move="chaos", dur="long", signs=["shut"])):
        assert any("ЭЭГ" in n or "ЭКГ" in n for n in one(**v)["notes"])


def tracks():
    run = "const E=require(process.argv[1]+'/nerve_event.js');console.log(JSON.stringify(Object.fromEntries(JSON.parse(process.argv[2]).map(k=>[k,E.eventTracks(k)]))))"
    return json.loads(subprocess.run(["node", "-e", run, str(ROOT / "scripts"), json.dumps(list(ev.EVENTS))], capture_output=True, text=True, check=True).stdout)


def test_the_drawing_shows_what_the_text_says():
    T = tracks()
    t = np.array(T["big"]["t"])
    first = lambda y, lim: t[np.argmax(np.abs(np.array(y) - np.array(y)[:60].mean()) > lim)]  # noqa: E731
    assert set(T) == set(ev.EVENTS) and all(len(x[k]) == len(t) for x in T.values() for k in ("aware", "eeg", "ecg", "emg"))
    for k in ("tremor", "chills", "carotid", "jerks"):
        assert min(T[k]["aware"]) > .95, k
    beats = lambda k, a, b: sum(1 for x, y in zip(t, T[k]["ecg"]) if a <= x < b and y > .5)  # noqa: E731
    for k in ("faint", "heart"):
        assert beats(k, -4, 6) < .4 * beats("tremor", -4, 6) and first(T[k]["aware"], .5) > -1
    big, func = np.array(T["big"]["eeg"]), np.array(T["func"]["eeg"])
    assert np.std(big[(t > 12) & (t < 28)]) > 2 * np.std(big[t < -2]) and np.std(func[(t > 5) & (t < 35)]) < 1.5 * np.std(func[t < -2])
    assert T["big"]["aware"][-1] < .2 < .9 < T["faint"]["aware"][-1]
    assert np.std(np.array(T["stuck"]["eeg"])[t > 40]) > 2 * np.std(np.array(T["stuck"]["eeg"])[t < -2])
