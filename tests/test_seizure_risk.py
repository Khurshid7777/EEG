"""2HELPS2B block of the case page: published rules, hints that never answer, and where the block is not shown."""
import json
import re

import pytest

from neurolens.outputs.case_dictionary import load_dictionary, load_risk
from neurolens.outputs.case_model import build_case
from neurolens.outputs.case_page import write_case
from neurolens.outputs.seizure_risk import build_risk
from test_case_model import event, result


def periodic(code="lpds", hz=1.5, t=10.0, ch=("C3",), lat="left", conf=0.7, **meta):
    return event(code, ch=ch, conf=conf, t=t, group="periodic", lat=lat) | {"acns": {"frequency_hz": hz}, "metadata": meta}


@pytest.fixture
def risk(configs):
    def make(events=(), **kw):
        r = result(events=events, **kw)
        return build_risk(build_case(r, load_dictionary(), configs.thresholds), r, load_risk(), lambda f: {"t": f["t0_best"]})
    return make


def hints(r, item):
    return next(i for i in r["items"] if i["id"] == item)["hints"]


def test_rules_are_the_published_ones():
    c = load_risk()
    assert {i["id"]: i["points"] for i in c["items"]} == {"lateral": 1, "sporadic": 1, "fast": 1, "plus": 1, "birds": 2, "prior": 1}
    assert len(c["table"]) == sum(i["points"] for i in c["items"]) + 1 == 8
    assert [int(re.search(r"\d+", x["risk"]["ru"])[0]) for x in c["table"]] == [5, 12, 27, 50, 73, 88, 95, 95]
    assert [x["seen"] for x in c["table"]] == [4, 15, 34, 55, 75, 93, 93, 93]
    assert [(p["from"], p["hours"], p["later"]) for p in c["plan"]] == [(0, 1, 3), (1, 12, 4), (2, 24, 3)]


def test_marks_are_shown_at_their_question_only(risk):
    r = risk([event("spike"), periodic("lpds", 1.5), periodic("gpds", 2.5, lat="generalized", ch=()), periodic("grda", 2.8, lat="generalized", ch=())])
    assert [h["title"]["en"] for h in hints(r, "lateral")] == [load_dictionary()["entries"]["lpds"]["title"]["en"]]
    assert hints(r, "sporadic")[0]["reliability"] == "failed"
    assert [h["hz"] for h in hints(r, "fast")] == [2.5]                      # whole-head discharges count, whole-head delta does not
    assert not hints(r, "birds") and not hints(r, "plus") and not hints(r, "prior")
    assert {i["id"] for i in r["items"] if i["searched"]} == {"lateral", "sporadic", "fast"}


def test_exactly_two_per_second_is_not_faster_than_two(risk):
    assert not hints(risk([periodic(hz=2.0)]), "fast") and hints(risk([periodic(hz=2.1)]), "fast")


def test_frequency_hint_belongs_to_its_side_and_leads_to_the_fast_place(risk):
    r = risk([periodic(hz=1.0, t=10, conf=.9), periodic(hz=2.4, t=600, conf=.6), periodic(hz=1.1, t=30, ch=("C4",), lat="right")])
    assert [(h["side"], h["hz"], h["curve"]["t"]) for h in hints(r, "fast")] == [("L", 2.4, 600.0)]
    assert {(h["side"], h["curve"]["t"]) for h in hints(r, "lateral")} == {("L", 10.0), ("R", 30.0)}


def test_doubtful_marks_are_called_weak_and_artefacts_are_not_shown(risk):
    r = risk([periodic(periodic_doubt="heartbeat"), event("spike", artefact=True)])
    assert [h["weak"] for h in hints(r, "lateral")] == [True] and not hints(r, "sporadic")


def test_possible_seizure_and_short_recording_are_said(risk):
    assert risk([event("ictal_ml", group="ictal")])["ictal"] and not risk()["ictal"]
    assert risk()["short"] and not risk(duration=4000.0, setting="routine")["short"]


@pytest.mark.parametrize("kw", [{"age": 9}, {"age": None}, {"duration": 9000.0}, {"flags": ["insufficient_eeg_channels:3"]},
                                {"flags": ["amplitude_implausible:0.1uV"]}, {"flags": ["digitized_from_image"]}])
def test_no_block_where_the_page_cannot_judge(risk, kw):
    assert risk(**kw) is None


def test_page_carries_questions_but_no_answer(configs, tmp_path):
    events = [periodic(hz=2.4), event("spike")]
    html = write_case(tmp_path, result(events=events), None, configs.thresholds).read_text(encoding="utf-8")
    case = json.loads(re.search(r"^const C=(.*);$", html, re.M)[1])
    assert "2HELPS2B" in case["risk"]["text"]["title"]["ru"] and "score" not in case["risk"]
    assert case["verdict"]["ru"] == "Заключение: x." and not case["critical"]
    child = write_case(tmp_path, result(events=events, age=9), None, configs.thresholds).read_text(encoding="utf-8")
    assert json.loads(re.search(r"^const C=(.*);$", child, re.M)[1])["risk"] is None
