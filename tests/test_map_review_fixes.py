"""Findings of the final review of the findings map."""
from neurolens.outputs.case_page import render_case
from test_case_model import case, event
from test_findings_map import map_of  # noqa: F401


def test_expected_mark_carries_the_verdict_and_handedness(map_of):  # noqa: F811
    rows = [{"symptom": "x", "verdict": "weak", "expected_regions": ["central"], "expected_sides": ["L"]}]
    m = map_of([], rows=rows)
    assert m["zones_by_id"]["central_L"]["expected"] == [{"symptom": "x", "verdict": "weak", "first": True}]
    assert "handedness" in m


def test_time_strip_covers_the_whole_record(configs):
    f = case(configs, events=[event(t=float(i)) for i in range(500)])["findings"][0]
    assert len(f["times"]) == 200 and f["times"][0] == 0.0 and f["times"][-1] == 499.0


def test_without_view_the_recorded_channels_are_used_and_quality_is_declared_unknown(map_of):  # noqa: F811
    m = map_of([], view=False, names=["C3", "C4"])
    assert m["zones_by_id"]["frontal_L"]["state"] == "no_electrodes" and not m["quality_known"] and m["coverage_known"]


def test_a_found_zone_still_shows_bad_quality(map_of):  # noqa: F811
    z = map_of([event(ch=("C3",))], bad={"C3": {"artefact": 0.95}})["zones_by_id"]["central_L"]
    assert z["state"] == "found" and z["poor"] is True


def test_a_midline_mark_does_not_make_an_unrecorded_zone_found(map_of):  # noqa: F811
    z = map_of([event("focal_slowing", ch=("Cz",), group="background")], channels=["Cz", "P3", "P4"])["zones_by_id"]["central_L"]
    assert z["state"] == "no_electrodes" and z["findings"] == [0]


def test_a_frontal_generalised_pattern_marks_the_frontal_zones(configs):
    f = case(configs, events=[event("firda", ch=("F3", "F4", "Fz"), group="periodic", lat="generalized")])["findings"][0]
    assert f["zones"] == ["frontal_L", "frontal_R"] and not f["whole_head"]
    g = case(configs, events=[event("grda", ch=("F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"), group="periodic", lat="generalized")])["findings"][0]
    assert g["whole_head"] and g["zones"] == []


def test_page_says_what_the_marks_do_not_mean(configs):
    html = render_case(case(configs))
    for s in ("это не находка и не подтверждение", "кольцо вокруг головы", "Качество записи по зонам не оценивалось",
              "показано", "тонкий пунктир без заливки", "Рука не указана, считаем правшой"):
        assert s in html, s
    assert "толстый контур" not in html
