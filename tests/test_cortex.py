import copy

import pytest

from neurolens.layer3_features.regional import REGIONS
from neurolens.outputs.case_dictionary import load_bedside, load_centers
from neurolens.outputs.cortex import build_cortex
from test_case_model import event
from test_findings_map import map_of  # noqa: F401

ZONES = [f"{r}_{s}" for r in REGIONS for s in "LR"]


@pytest.fixture
def cortex_of(map_of):  # noqa: F811
    def make(events, confirmed=("vision",), **kw):
        centers = copy.deepcopy(load_centers())
        for k, c in centers["centers"].items():
            c["status"] = "confirmed" if k in confirmed else "anatomy_only"
        return build_cortex(map_of(events, **kw), centers, load_bedside())
    return make


def _t(cx, zone, test):
    return next(t for t in cx["tests"] if t["zone"] == zone and t["id"] == test)


def _pair(cx, zone="occipital_L", test="count_fingers"):
    t = _t(cx, zone, test)
    return t["if_impaired"], t["if_preserved"]


def test_mark_in_zone(cortex_of):
    cx = cortex_of([event("focal_slowing", ch=("O1",), group="background")])
    assert _pair(cx) == ("match", "kept") and _t(cx, "occipital_L", "count_fingers")["reliability"] == "not_checked"
    assert _pair(cx, "occipital_R") == ("silent", "kept_silent")


def test_failed_or_weak_only_is_not_a_match(cortex_of):
    assert _pair(cortex_of([event("spike", ch=("O1",))])) == ("unreliable", "kept")
    assert _pair(cortex_of([event("focal_slowing", ch=("O1",), conf=0.1, group="background")])) == ("unreliable", "kept")


def test_quiet_unjudged_and_missing_electrode(cortex_of):
    from test_findings_map import ALL
    assert _pair(cortex_of([])) == ("silent", "kept_silent")
    assert _pair(cortex_of([], bad={"O1": {"flat": 1.0}})) == ("silent", "kept_silent")
    assert _pair(cortex_of([], channels=[c for c in ALL if c != "O1"])) == ("silent", "kept_silent")


def test_unproven_centre_is_never_compared(cortex_of):
    cx = cortex_of([event("focal_slowing", ch=("C3",), group="background")])
    assert _pair(cx, "central_L", "arm_drift") == ("not_linked", "not_linked")
    assert _pair(cx, "occipital_L", "name_picture") == ("not_linked", "not_linked")
    assert _pair(cortex_of([event("focal_slowing", ch=("C3",), group="background")], confirmed=("movement",)), "central_L", "arm_drift") == ("match", "kept")


def test_midline_and_whole_head_are_not_a_match(cortex_of):
    mid = cortex_of([event("focal_slowing", ch=("Cz",), group="background")], confirmed=("movement",))
    assert _pair(mid, "central_L", "arm_drift") == ("silent", "kept_silent")
    whole = cortex_of([event("background_slowing", ch=(), group="background")])
    assert _pair(whole)[0] == "silent"


def test_real_statuses_compare_vision_only(map_of):  # noqa: F811
    cx = build_cortex(map_of([event("focal_slowing", ch=("O1",), group="background")]), load_centers(), load_bedside())
    assert {t["center"] for t in cx["tests"] if t["if_impaired"] != "not_linked"} == {"vision"}


def test_opposite_side_is_named(cortex_of):
    cx = cortex_of([])
    for test in ("arm_drift", "finger_taps", "which_finger", "finger_position"):
        l, r = _t(cx, "central_L", test)["do"], _t(cx, "central_R", test)["do"]
        assert "правой" in l["ru"] and "левой" not in l["ru"] and "левой" in r["ru"] and "правой" not in r["ru"]
        assert "o‘ng" in l["uz"].lower() and "chap" in r["uz"].lower()
    assert all("{" not in t["do"][g] for t in cx["tests"] for g in ("ru", "uz"))


def test_speech_side_follows_the_hand(cortex_of, map_of):  # noqa: F811
    rows = [{"symptom": "афазия", "expected_regions": [], "verdict": "none"}]
    speech = lambda cx: {(t["id"], t["zone"]) for t in cx["tests"] if t["center"] in ("broca", "wernicke")}
    assert speech(cortex_of([], rows=rows)) == {("fluent_speech", "frontal_L"), ("two_step_command", "temporal_L")}
    m = map_of([], hand="left")
    left = build_cortex(m, load_centers(), load_bedside())
    assert speech(left) == {("fluent_speech", "frontal_L"), ("two_step_command", "temporal_L"), ("fluent_speech", "frontal_R"), ("two_step_command", "temporal_R")}


def test_two_to_four_tests_in_every_zone(cortex_of):
    cx = cortex_of([])
    n = {z: sum(t["zone"] == z for t in cx["tests"]) for z in ZONES}
    assert all(2 <= v <= 4 for v in n.values()), n
    assert all(t["name"]["ru"] for t in cx["tests"])
    sided = [t["key"] for t in cx["tests"] if t["sided"]]
    assert len(set(sided)) == len(sided)


def test_texts_are_bilingual_and_unreviewed():
    d = load_bedside()
    assert d["reviewed_by_doctor"] is False
    for t in d["tests"]:
        assert all(t[f][g] for f in ("name", "do", "normal") for g in ("ru", "uz")), t["id"]
        assert t["center"] is None or set(t["zones"]) <= set(load_centers()["centers"][t["center"]]["zones"]), t["id"]


def test_no_map_no_cortex():
    assert build_cortex(None, load_centers(), load_bedside()) is None


def test_a_mark_on_both_sides_of_the_head_is_not_a_match(cortex_of):
    """Real records: one seizure mark listed in nine zones of ten says nothing about the occipital zone or its side."""
    from test_findings_map import ALL
    lateral = tuple(c for c in ALL if not c.endswith("z"))
    for ch in (lateral, ("O1", "O2"), ("O1", "F4")):
        cx = cortex_of([event("ictal_ml", ch=ch)])
        assert _pair(cx) == ("wide", "kept"), ch
    # a mark of one side still counts, whatever else is marked elsewhere
    both = cortex_of([event("ictal_ml", ch=lateral), event("focal_slowing", ch=("O1", "P3"), group="background")])
    assert _pair(both) == ("match", "kept") and _pair(both, "occipital_R") == ("wide", "kept")


def test_checks_without_a_side_share_one_mark(cortex_of, map_of):  # noqa: F811
    for cx in (cortex_of([]), build_cortex(map_of([], hand="left"), load_centers(), load_bedside())):
        for t in cx["tests"]:
            assert t["sided"] == ("{opp}" in next(b["do"]["ru"] for b in load_bedside()["tests"] if b["id"] == t["id"])), t["id"]
            assert t["key"] == (f"{t['zone']}:{t['id']}" if t["sided"] else t["id"])


def test_extinction_is_not_compared_with_the_occipital_zone(cortex_of):
    t = [t for t in cortex_of([])["tests"] if t["id"] == "both_sides_at_once"]
    assert {x["zone"] for x in t} == {"parietal_L", "parietal_R"} and not any(x["linked"] for x in t)


def test_checks_placed_by_the_hand_say_so(cortex_of):
    by_hand = {t["id"] for t in cortex_of([])["tests"] if t["by_hand"]}
    assert by_hand == {"fluent_speech", "two_step_command", "show_use"}
