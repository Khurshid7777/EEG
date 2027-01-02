"""Increment 244: what happened stands on the sheet about one person and goes into the file (docs/increment244_protocol.md)."""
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
import nerve_event as ev  # noqa: E402
import nerve_event_kid as kid  # noqa: E402
import nerve_whole as whole  # noqa: E402
from build_nerve_page import exam_data  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed")
RUN = """const p=process.argv[1]+'/nerve_',X=require(p+'exam.js'),N=require(p+'enmg.js'),A=require(p+'ear.js'),V=require(p+'auto.js'),W=require(p+'whole.js'),Q=require(p+'event.js'),S=require(p+'sum.js'),d=JSON.parse(require('fs').readFileSync(0)),
B={exam:d.E,enmg:d.N,ear:d.A,veg:d.V,event:d.Q,event_kid:d.K},F={rank:X.rank,urgent:X.urgent,quiet:X.quiet,enmgRead:N.enmgRead,earRead:A.earRead,autoRead:V.autoRead,wholeRead:W.wholeRead,eventRead:Q.eventRead,kidRead:Q.kidRead};
console.log(JSON.stringify(d.asks.map(a=>({sum:S.sumRead(d.D,B,a,F),back:S.personRead(d.D,B,a.text||S.personPack(a)),own:a.event?(a.event.who==='kid'?Q.kidRead(a.event.v).red:Q.eventRead(d.Q,a.event.v).ambulance):[]}))))"""


def many(*asks):
    p = subprocess.run(["node", "-e", RUN, str(ROOT / "scripts")], capture_output=True, text=True,
                       input=json.dumps({"D": whole.data(), "E": exam_data(), "N": enmg.data(), "A": ear.data(), "V": auto.data(), "Q": ev.data(), "K": kid.data(), "asks": list(asks)}))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


def blind():
    load = lambda n: json.loads((ROOT / f"scripts/{n}.json").read_text(encoding="utf-8"))  # noqa: E731
    out = [{"who": "adult", "v": {"age": c["age"], **c["answers"]}} for n in (1, 2) for c in load(f"nerve_event_cases{n}")]
    return out + [{"who": "kid", "v": c["answers"]} for n in (1, 2, 3) for c in load(f"nerve_event_kid_cases{n}")]


def test_all_two_hundred_stories():
    cases = blind()
    assert len(cases) == 200
    words = {w: {k: dict(a) for k, _, _, a in m.QUESTIONS} for w, m in (("adult", ev), ("kid", kid))}
    for e, r in zip(cases, many(*[{"event": e} for e in cases])):
        s, t = r["sum"], json.dumps(r["sum"], ensure_ascii=False)
        said = " ".join(x["answers"] for x in s["event"]["rows"])
        for k, x in e["v"].items():
            for a in x if isinstance(x, list) else [x]:
                assert (str(a) if k == "age" and e["who"] == "adult" else words[e["who"]][k][a]) in said, (k, a)
        assert s["urgent"][: len(r["own"])] == r["own"] and not s["calm"] and not s["empty"]
        assert not any(n.lower() in t.lower() for m in (ev, kid) for n in m.EVENTS.values()), t
        assert r["back"]["ok"] and r["back"]["skipped"] == 0 and r["back"]["state"]["event"] == e


LOSS = {"who": "adult", "v": {"age": 40, "aware": "no", "move": "limp", "now": "over"}}


def links(**more):
    return " ".join(many({"event": LOSS, **more})[0]["sum"]["event"]["links"])


def test_how_the_examinations_belong_to_the_event():
    empty = links()
    assert "ЭЭГ не внесена" in empty and "Давление лёжа и стоя не внесено" in empty and "ЭКГ" in empty
    assert "не исключает" in links(eeg={"kind": "ok"}) and "не доказывают" in links(eeg={"kind": "spike", "area": "temporal", "side": "L"}) and "похож" in links(eeg={"kind": "seizure"})
    falls = links(veg=auto.presets()["release"]["v"])
    assert "давление падает" in falls and "не исключает" in falls
    flat = links(veg={k: v for k, v in auto.HEALTHY.items() if k != "ill"})
    assert "не упало" in flat and "не исключает" in flat
    assert "вместе с событием" in links(marks={"foot_up|L": "bad"})
    shake = many({"event": {"who": "adult", "v": {"age": 60, "aware": "yes", "move": "rhythm", "now": "often"}}, "enmg": enmg.HEALTHY})[0]["sum"]["event"]["links"]
    assert any("датчик" in x for x in shake) and not any("Давление лёжа" in x for x in shake)


def test_a_wrong_form_for_the_age_is_noticed():
    assert "Ребёнок" in " ".join(many({"event": LOSS, "veg": {"age": 9}})[0]["sum"]["event"]["links"])
    assert "Взрослый" in " ".join(many({"event": {"who": "kid", "v": {"age": "teen", "aware": "no"}}, "veg": {"age": 44}})[0]["sum"]["event"]["links"])


def test_without_a_story_nothing_changes():
    r = many({"marks": {"foot_up|L": "bad"}})[0]
    assert r["sum"]["event"] is None and "event" not in json.dumps(r["back"]["state"].get("event") or "")


def test_a_strange_story_is_left_out_aloud():
    f = lambda e: {"text": json.dumps({"kind": "nerve_person", "version": 1, "event": e})}  # noqa: E731
    a, b, c = (x["back"] for x in many(f({"who": "adult", "v": {"age": 40, "aware": "no", "move": "<img>", "hack": "x", "before": ["pain", "moon"]}}), f({"who": "alien", "v": {"aware": "no"}}), f({"who": "kid", "v": {"age": 7, "signs": "blue", "__proto__x": 1}})))
    assert a["state"]["event"] == {"who": "adult", "v": {"age": 40, "aware": "no", "before": ["pain"]}} and a["skipped"] == 3
    assert b["state"]["event"] is None and b["skipped"] >= 1 and c["state"]["event"] is None and c["skipped"] >= 2


def test_on_the_page():
    ui, page = ((ROOT / "scripts" / n).read_text(encoding="utf-8") for n in ("nerve_sum_ui.js", "nerve_page.html"))
    assert "Что случилось" in ui and "event:" in ui and "они не попадают" not in page
