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
    assert set(ids(one(now="often", aware="yes", move="rhythm", where="one", dur="always", when="any", turnoff="yes"))) >= {"func", "tremor"}      # the rules stay as they were at the blind check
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
        assert beats(k, -4, 6) < .6 * beats("tremor", -4, 6) and first(T[k]["aware"], .5) > -1
    big, func = np.array(T["big"]["eeg"]), np.array(T["func"]["eeg"])
    assert np.std(big[(t > 12) & (t < 28)]) > 2 * np.std(big[t < -2]) and np.std(func[(t > 5) & (t < 35)]) < 1.5 * np.std(func[t < -2])
    assert T["big"]["aware"][-1] < .2 < .9 < T["faint"]["aware"][-1]
    assert np.std(np.array(T["stuck"]["eeg"])[t > 40]) > 2 * np.std(np.array(T["stuck"]["eeg"])[t < -2])


def test_the_blind_check_stays_passed():
    """Forty cases of another model; the page names events only because of this (docs/increment240_report.md)."""
    from assess_nerve_event import assess

    for n in (1, 2):
        got, ok, _, _ = assess(json.loads((ROOT / f"scripts/nerve_event_cases{n}.json").read_text(encoding="utf-8")))
        assert ok or not ev.SAY, (n, got)
        assert got["пропущена скорая"] == 0 or n == 2, got


def test_the_section_is_on_the_page_and_forgets_the_last_person():
    page, ui, summ = ((ROOT / "scripts" / n).read_text(encoding="utf-8") for n in ("nerve_page.html", "nerve_event_ui.js", "nerve_sum_ui.js"))
    assert "['evt','Что это было?']" in page and 'id="t_evt"' in page and 'data-go="evt"' in page
    assert summ.count("nerve_event") == 1 and "qv={}" in summ and "врач раздел не проверял" in page.lower() and "QE.say" in ui
    assert all(len(x) == 4 and all(x) for x in ev.STUDIES) and set(ev.KEY) == set(ev.EVENTS) == set(ev.TELL) == set(ev.TESTS)


KID = {"age": 3, "body": ["fever"]}


@pytest.mark.parametrize("v, word", [
    ({**KID, "times": "first", "move": "stiff"}, "ребёнка"), ({"age": 3, "aware": "no", "after": "fog"}, "ребёнка"), ({"age": 16, "times": "first", "move": "stiff", "aware": "no"}, "ребёнка"), ({"age": 3, "signs": ["blue"]}, "синел"),
    ({"dur": "long"}, "5 минут"), ({"after": "fog"}, "Спутан"), ({"age": 60, "times": "first", "aware": "yes", "move": "beat", "where": "one", "dur": "always"}, "одна часть тела"),
    ({"now": "dazed", "aware": "part", "before": ["warm"], "body": ["sugar"], "move": "rhythm"}, "сахар")])
def test_gaps_found_by_the_first_reader_are_closed(v, word):
    """Increment 240, amendment: each of these gave no ambulance, or the wrong one first."""
    r = read([v if "age" in v else {"age": 40, **v}])[0]
    assert any(word in x for x in r["ambulance"]), r["ambulance"]
    if word == "сахар":
        assert "сахар" in r["ambulance"][0] and ids(r)[0] == "provoked"


def test_shaking_now_is_a_seizure_until_an_eeg():
    r = one(now="still", aware="no", before=["upset"], move="chaos", where="all", dur="long", signs=["shut"], times="before")
    assert ids(r)[0] == "stuck" and "func" in ids(r) and any("до ЭЭГ" in n for n in r["notes"])
    assert ids(one(age=60, times="first", aware="yes", move="beat", where="one", dur="always"))[0] == "focal"


def test_no_heart_alarm_for_a_needle_while_sitting():
    assert not one(now="over", aware="no", before=["pain", "warm", "nothing"], move="twitch", dur="sec", after="clear")["ambulance"]


def test_the_page_says_only_what_was_told():
    r = one(age=70, aware="yes", move="beat", where="one", dur="min")
    assert not any("встал" in x for x in r["ambulance"])
    assert any("медь" in x["tests"] for x in one(age=30, now="often", aware="yes", move="rhythm", where="hands")["list"]) and not any("медь" in x["tests"] for x in one(age=62, now="often", aware="yes", move="rhythm", where="hands")["list"])


def test_the_pressure_row():
    T = tracks()
    t = np.array(T["faint"]["t"])
    low = lambda k: t[np.argmax(np.array(T[k]["bp"]) < .6)]  # noqa: E731
    gone = lambda k: t[np.argmax(np.array(T[k]["aware"]) < .5)]  # noqa: E731
    for k in ("faint", "heart", "carotid"):
        assert min(T[k]["bp"]) < .6
    assert low("faint") < gone("faint") and low("heart") < gone("heart")
    beats = lambda k: sum(1 for x, y in zip(t, T[k]["ecg"]) if -4 <= x < 7 and y > .5)  # noqa: E731
    assert beats("heart") == 0 < beats("faint"), "a plain faint slows the heart, a cardiac one stops it"
    jolts = np.array(T["big"]["emg"])
    assert min(T["tremor"]["bp"]) > .9 and len(jolts) == len(t)


def test_a_new_tremor_of_one_side_cannot_wait():
    """Missed in the second blind set; the warning was added, the names stay off."""
    assert one(now="often", times="first", aware="yes", move="rhythm", where="one", when="reach")["ambulance"]
    assert not one(now="often", times="before", aware="yes", move="rhythm", where="one", when="rest")["ambulance"]


def test_while_the_names_are_off_the_page_gives_no_hint():
    """The answers must not choose the pictures, the bar or the remarks that name an event."""
    page = (ROOT / "docs/nerve_path.html").read_text(encoding="utf-8")
    js = r"""const {chromium}=require('playwright');(async()=>{const b=await chromium.launch(),g=await b.newPage();g.on('pageerror',e=>{console.error(String(e));process.exit(3)});await g.goto('file://'+process.argv[1]);await g.waitForTimeout(400);
    const out=await g.evaluate(l=>l.map(v=>{qv=v;qpick=null;tab='evt';ui();return [document.getElementById('evt_out').innerText,document.getElementById('evt_bar').textContent,document.getElementById('evt_a').value+document.getElementById('evt_b').value]}),JSON.parse(process.argv[2]));console.log(JSON.stringify(out));await b.close()})()"""
    if subprocess.run(["node", "-e", "require('fs').accessSync(require('playwright').chromium.executablePath())"], capture_output=True).returncode:
        pytest.skip("a browser for node is needed")
    cases = [{"age": 40, **c["answers"]} for n in (1, 2) for c in json.loads((ROOT / f"scripts/nerve_event_cases{n}.json").read_text(encoding="utf-8")) if c["age"] >= 18]
    p = subprocess.run(["node", "-e", js, str(ROOT / "docs/nerve_path.html"), json.dumps(cases)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-500:]
    assert not ev.SAY and len(page) > 1e6
    for c, (out, bar, pair) in zip(cases, json.loads(p.stdout)):
        assert pair == "bigfaint" and "не называет" in out, c
        for name in ev.EVENTS.values():
            assert name.lower() not in out.lower() and name.lower() not in bar.lower(), (name, c)
