import pytest

from neurolens.outputs.case_dictionary import load_zones
from neurolens.outputs.findings_map import build_map
from neurolens.outputs.case_dictionary import load_dictionary
from neurolens.outputs.case_model import build_case
from neurolens.outputs.quality import CODES
from test_case_model import event, result

ALL = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz", "C3", "C4", "Cz", "T3", "T4", "T5", "T6", "P3", "P4", "Pz", "O1", "O2"]


def _view(channels, bad):
    share = {k: [float((bad.get(c) or {}).get(k, 0.0)) for c in channels] for k in CODES}
    return {"series": {"channels": channels}, "qual": {"channels": channels, "codes": list(CODES), "share": share}}


@pytest.fixture
def map_of(configs):
    def make(events, channels=ALL, bad=None, rows=None, age=40, view=True, names=None, hand=None):
        r = result(events=events, age=age, symptoms={"rows": rows} if rows else None)
        r["recording"].setdefault("context", {})["handedness"] = hand
        if names:
            r["recording"]["channel_names"] = names
        c = build_case(r, load_dictionary(), configs.thresholds)
        m = build_map(c, r, _view(channels, bad or {}) if view else None, load_zones())
        if m:
            m["zones_by_id"] = {z["id"]: z for z in m["zones"]}
        return m
    return make


def test_level_is_the_most_reliable_finding(map_of):
    z = map_of([event("spike", ch=("C3",)), event("focal_slowing", ch=("C3",), group="background")])["zones_by_id"]["central_L"]
    assert z["state"] == "found" and z["level"] == "not_checked"


def test_minor_findings_are_listed_but_do_not_colour(map_of):
    z = map_of([event(ch=("C3",), conf=0.1)])["zones_by_id"]["central_L"]
    assert z["state"] == "found" and z["level"] is None and len(z["findings"]) == 1


def test_no_electrodes_and_unjudged(map_of):
    m = map_of([], channels=["C3", "C4", "P3", "P4"], bad={"C3": {"artefact": 0.9}, "P3": {"mains": 1.0}})["zones_by_id"]
    assert m["frontal_L"]["state"] == "no_electrodes"
    assert m["central_L"]["state"] == "unjudged" and m["parietal_L"]["state"] == "empty"


def test_midline_is_attached_to_both_halves_without_a_level(map_of):
    m = map_of([event("focal_slowing", ch=("Cz",), group="background")])
    for k in ("central_L", "central_R"):
        assert m["zones_by_id"][k]["findings"] == [0] and m["zones_by_id"][k]["level"] is None
    assert m["items"][0]["midline"] == ["central"]


def test_whole_head_and_unplaced(map_of):
    m = map_of([event("grda", ch=(), group="periodic", lat="generalized"), event("spike", ch=())])
    assert len(m["whole_head"]) == 1 and len(m["unplaced"]) == 1


def test_expected_from_symptoms_marks_both_sides_when_unknown(map_of):
    rows = [{"symptom": "x", "expected_regions": ["occipital"], "expected_sides": None}]
    m = map_of([], rows=rows)["zones_by_id"]
    assert [e["symptom"] for e in m["occipital_L"]["expected"]] == ["x"] == [e["symptom"] for e in m["occipital_R"]["expected"]]


def test_without_view_nothing_is_called_unjudged(map_of):
    m = map_of([], view=False)["zones_by_id"]
    assert {z["state"] for z in m.values()} == {"empty"}


def test_child_has_no_map(map_of):
    assert map_of([], age=9) is None


def test_a_midline_mark_is_told_apart_from_a_sided_one(map_of):
    m = map_of([event("focal_slowing", ch=("C4", "Cz"), group="background")])["zones_by_id"]
    assert m["central_L"]["midline_only"] == [0] and m["central_R"]["midline_only"] == []


def test_hand_is_known_without_symptoms_and_an_assumed_one_is_not_stated(map_of):
    rows = [{"symptom": "афазия", "expected_regions": [], "verdict": "none"}]
    assert [map_of([], hand=h)["handedness"] for h in ("left", "right", None)] == ["left", "right", None]
    assert map_of([], rows=rows)["handedness"] is None
