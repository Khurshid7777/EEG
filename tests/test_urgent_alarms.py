"""The count of unnecessary urgent warnings (increment 212)."""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from assess_urgent_alarms import count, warnings  # noqa: E402


def test_count_keeps_misses_and_false_alarms_apart():
    c = [{"id": i, "urgent": u} for i, u in enumerate([True, True, False, False, False])]
    assert count(c, [["x"], [], ["x"], [], []]) == {"urgent": 2, "caught": 1, "missed": [1], "routine": 3, "false": [2]}


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
def test_rules_are_really_asked():
    a, b = warnings([{"speech|M": "bad"}, {"foot_up|L": "bad"}])
    assert a and not b


OLD = {"old|M": "bad"}


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
def test_an_old_steady_illness_is_not_hurried():
    both = lambda v, *k: {f"{x}|{s}": v for x in k for s in "LR"}  # noqa: E731
    steady = [{"speech|M": "bad"}, {"sudden|M": "bad", "fing_ext|R": "bad", "smile|R": "bad"}, {"seizure|M": "bad"}, {"horner|L": "bad"}, both("bad", "babinski"), {**both("bad", "knee_ext", "hip_flex"), **both("low", "r_knee", "r_ankle")}]
    assert all(warnings(steady)) and not any(warnings([{**m, **OLD} for m in steady]))


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
def test_an_old_illness_never_hides_these():
    loud = [{"passed|M": "bad"}, {"headache|M": "bad"}, {"vertigo|M": "bad"}, {"cold|M": "bad"}, {"saddle|M": "bad"}, {"breath|M": "bad"}, {"rising|M": "bad"}, {"ptosis|R": "bad", "pupil|R": "bad"}, {"ptosis|R": "bad", "diplopia|M": "bad"}]
    assert all(warnings([{**m, **OLD} for m in loud]))


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
def test_the_page_says_why_it_is_silent_and_the_place_stays():
    import json
    import subprocess

    from build_nerve_page import exam_data

    js = "const X=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0)),r=m=>X.rank(d.E,m).map(h=>[h.id,h.left]);console.log(JSON.stringify([X.quiet({...d.m,'old|M':'bad'}),X.quiet(d.m),X.quiet({'old|M':'bad'}),r(d.m),r({...d.m,'old|M':'bad'})]))"
    m = {"babinski|L": "bad", "babinski|R": "bad", "foot_up|L": "bad", "foot_up|R": "bad"}
    p = subprocess.run(["node", "-e", js, str(Path(__file__).resolve().parents[1] / "scripts/nerve_exam.js")], capture_output=True, text=True, input=json.dumps({"E": exam_data(), "m": m}), check=True)
    a, b, c, d, e = json.loads(p.stdout)
    assert "ничего нового" in a and not b and not c and d == e


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
def test_blind_cases_stay_as_measured():
    """Written by models that did not see the rules; the second set was counted once on frozen rules (docs/increment212_report.md)."""
    import json

    for n, most in ((1, 8), (2, 5)):
        c = json.loads((Path(__file__).resolve().parents[1] / f"scripts/nerve_urgent_cases{n}.json").read_text(encoding="utf-8"))
        r = count(c, warnings([x["marks"] for x in c]))
        assert r["caught"] == r["urgent"] == 30 and len(r["false"]) <= most, r
