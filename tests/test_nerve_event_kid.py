"""Increment 242: children's part of "What was it?" (docs/increment242_protocol.md): what cannot wait, never a name."""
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
import nerve_event_kid as kid  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
RUN = "const E=require(process.argv[1]+'/nerve_event.js');console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0)).map(v=>E.kidRead(v))))"


def read(cases):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], input=json.dumps(cases), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-600:]
    return json.loads(p.stdout)


FEB = {"age": "tod", "now": "well", "times": "first", "aware": "no", "body": ["fever"], "move": "stiff", "dur": "min", "after": "nap"}
CRY = {"age": "tod", "now": "well", "times": "before", "aware": "no", "before": ["cry"], "move": "limp", "dur": "sec", "signs": ["blue"], "after": "clear"}


@pytest.mark.parametrize("v", [
    FEB, {**FEB, "times": "day"}, {**FEB, "times": "before", "body": ["fever", "febrile"], "move": "one"}, {**FEB, "times": "before", "dur": "long"}, {**FEB, "times": "before", "after": "fog"}, {**FEB, "times": "before", "after": "weak"},
    {"age": "inf", "body": ["fever"]}, {"age": "new", "body": ["fever"]}, {"age": "tod", "body": ["sick"]}, {"age": "tod", "body": ["poison"]}, {"age": "inf", "move": "nod"}, {"age": "tod", "move": "nod", "body": ["regress"]},
    {"age": "new", "move": "one"}, {"age": "new", "move": "tremble", "signs": ["unheld"]}, {"age": "teen", "aware": "no", "before": ["effort"], "move": "limp", "after": "clear"}, {"age": "teen", "aware": "no", "before": ["stand"], "body": ["heart"], "after": "clear"},
    {"age": "kid", "now": "still"}, {"age": "kid", "now": "dazed"}, {"age": "kid", "aware": "no", "move": "stiff", "times": "first"}, {"age": "kid", "aware": "no"}, {**CRY, "times": "first"}, {**CRY, "dur": "min"}, {**CRY, "before": ["nothing"]},
    {"age": "kid", "body": ["epi"], "times": "before", "move": "stiff", "dur": "long"}, {"age": "kid", "body": ["sugar"], "aware": "part"}, {"age": "kid", "body": ["head"], "aware": "part"}, {"age": "tod", "body": ["fever"], "now": "ill"}, {"age": "new", "now": "ill", "move": "tremble", "signs": ["held"]}])
def test_what_cannot_wait(v):
    assert read([v])[0]["red"], v


@pytest.mark.parametrize("v", [
    CRY, {**FEB, "times": "before", "body": ["fever", "febrile"]}, {"age": "kid", "now": "well", "times": "before", "body": ["epi"], "aware": "no", "move": "stiff", "dur": "min", "after": "nap"},
    {"age": "teen", "now": "well", "times": "first", "aware": "no", "before": ["stand"], "move": "limp", "dur": "sec", "signs": ["pale"], "after": "clear"}, {"age": "kid", "now": "often", "aware": "no", "move": "freeze", "dur": "sec", "after": "clear"},
    {"age": "new", "now": "well", "move": "tremble", "before": ["touch"], "signs": ["held"]}, {"age": "inf", "before": ["sleep"], "move": "jerk", "now": "well"}, {"age": "tod", "aware": "yes", "body": ["fever"], "move": "shiver"}, {"age": "kid", "now": "well", "aware": "yes", "body": ["fever"], "move": "shiver", "dur": "long"}])
def test_what_needs_a_physician_but_no_ambulance(v):
    r = read([v])[0]
    assert not r["red"] and r["soon"], (v, r)


def test_no_calm_words_in_any_state():
    keys = [(k, [a] if m else a) for k, _, m, l in kid.QUESTIONS for a, _ in l]
    cases = [{}] + [dict([x]) for x in keys] + [dict([x, y]) for x, y in itertools.combinations(keys, 2) if x[0] != y[0]]
    for v, r in zip(cases, read(cases)):
        t = json.dumps(r, ensure_ascii=False).lower()
        assert not re.search("не опасно|норма|здоров|ничего страшн|пройдёт само", t), v
        assert not any(n.lower() in t for n in kid.EVENTS.values()), v


def test_every_event_is_complete_and_without_treatment():
    assert set(kid.EVENTS) == set(kid.TELL) == set(kid.TESTS) == set(kid.SIGNS) == set(kid.DRAW)
    assert all(len(a) >= 2 and (b or k == "infect") for k, (a, b) in kid.SIGNS.items()) and set(kid.URGENT) | set(kid.CAP) <= set(kid.EVENTS)
    t = json.dumps(kid.data(), ensure_ascii=False).lower()
    assert not re.search(r"диазепам|лоразепам|мидазолам|\bмг\b|доза|парацетамол|прогноз", t)


def tracks(kinds):
    run = "const E=require(process.argv[1]+'/nerve_event.js');console.log(JSON.stringify(Object.fromEntries(JSON.parse(process.argv[2]).map(k=>[k,E.eventTracks(k)]))))"
    return json.loads(subprocess.run(["node", "-e", run, str(ROOT / "scripts"), json.dumps(kinds)], capture_output=True, text=True, check=True).stdout)


def test_drawings_of_children():
    T = {k: {a: np.array(b) for a, b in x.items()} for k, x in tracks(["absence", "spasm", "breath", "jitter", "nod_sleep"]).items()}
    t = T["absence"]["t"]
    inside, outside = (t > 1) & (t < 9), t > 14
    assert np.std(T["absence"]["eeg"][inside]) > 2 * np.std(T["absence"]["eeg"][outside]) and T["absence"]["aware"][inside].max() < .3 and T["absence"]["aware"][outside].min() > .95, "a staring spell ends at once"
    assert np.std(T["absence"]["emg"][inside]) < .1
    bursts = np.diff((np.abs(T["spasm"]["emg"]) > .6).astype(int)) == 1
    starts = t[1:][bursts]
    assert 5 <= 1 + np.sum(np.diff(starts) > 2) <= 9, "spasms come in a row"
    assert T["breath"]["aware"].min() < .1 and T["breath"]["aware"][t > 25].min() > .95
    beats = lambda k, a, b: T[k]["ecg"][(t >= a) & (t < b)].sum()  # noqa: E731
    assert beats("breath", 0, 12) < beats("jitter", 0, 12)
    assert T["jitter"]["aware"].min() > .95 and np.std(T["jitter"]["emg"][t > 25]) < .3 * np.std(T["jitter"]["emg"][(t > 2) & (t < 18)]), "it stops when the hand is held"


def test_on_the_page():
    page, ui = ((ROOT / "scripts" / n).read_text(encoding="utf-8") for n in ("nerve_page.html", "nerve_event_ui.js"))
    assert 'id="evt_who"' in page and "kidRead" in ui and "nerve_event_kid" in ui and "nerve_event_kid" in (ROOT / "scripts/nerve_sum_ui.js").read_text(encoding="utf-8")


def test_the_blind_check_of_children_stays_passed():
    from assess_nerve_event_kid import assess

    for n in (1, 2, 3):
        got, ok, _ = assess(json.loads((ROOT / f"scripts/nerve_event_kid_cases{n}.json").read_text(encoding="utf-8")))
        assert ok and got["пропущено"] == 0, (n, got)


@pytest.mark.parametrize("v", [
    {"age": "tod", "times": "before", "body": ["fever", "febrile"], "move": "stiff"}, {"age": "tod", "times": "before", "body": ["fever", "febrile"], "move": "stiff", "aware": "no", "after": "nap"}, {"age": "tod", "body": ["fever"], "move": "shiver", "signs": ["blue"]},
    {"age": "kid", "times": "before", "body": ["epi"], "move": "stiff"}, {"age": "kid", "now": "often", "times": "before", "body": ["epi"], "move": "stiff", "dur": "min"}, {"age": "kid", "now": "well", "times": "before", "body": ["epi"], "before": ["effort"], "move": "stiff", "dur": "min", "after": "nap"},
    {"age": "inf", "before": ["hit"]}, {"age": "new", "before": ["hit"], "now": "well"}, {"age": "inf", "body": ["head"]}, {"age": "tod", "before": ["hit"], "now": "ill"}, {"age": "teen", "body": ["heart"], "before": ["effort"], "signs": ["pale"]},
    {"age": "teen", "body": ["heart"], "before": ["touch"], "move": "limp"}, {"age": "kid", "body": ["sugar"], "move": "freeze"}, {"age": "inf", "before": ["wake"], "move": "jerk", "now": "often"}, {"age": "inf", "body": ["regress"]},
    {"age": "new", "dur": "min"}, {"age": "inf", "signs": ["pale"]}, {"age": "kid", "body": ["head"], "move": "jerk"}, {"move": "nod"}])
def test_missing_answers_never_soften(v):
    """Amendment: milder words only when it is stated that all is over, how long it lasted and that the child came round."""
    assert read([v])[0]["red"], v


@pytest.mark.parametrize("v, word", [
    ({"age": "teen", "body": ["heart"]}, "ЭКГ"), ({"age": "kid", "times": "day"}, "сегодня"), ({"age": "new", "move": "shiver"}, "сегодня"), ({"age": "kid", "move": "freeze", "signs": ["eyes"]}, "сегодня"), ({"age": "teen", "before": ["wake"], "move": "jerk"}, "ЭЭГ")])
def test_a_term_is_always_given(v, word):
    r = read([v])[0]
    assert any(word in x for x in r["red"] + r["soon"]), r


def test_what_is_common_is_not_an_alarm():
    assert not read([{"age": "kid", "now": "often", "times": "day", "move": "freeze", "dur": "sec", "after": "clear"}])[0]["red"]
    assert not any("впервые" in x for x in read([{"age": "tod", "now": "often", "before": ["cry"], "move": "limp", "signs": ["pale"]}])[0]["red"])
    assert not read([{"age": "kid", "now": "still", "aware": "yes", "body": ["fever"], "move": "shiver"}])[0]["red"]
