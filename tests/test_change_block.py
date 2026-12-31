"""Increment 194: the block of the case page about what changed since the last EEG."""
import copy
import json

import pytest

from neurolens.outputs.case_dictionary import load_dictionary, ui_texts
from neurolens.outputs.case_model import build_case
from neurolens.outputs.change_block import build_change, prior_view
from neurolens.pipeline.serial import compare, load_limits


def ev(code, conf=0.9, t=10.0):
    return {"code": code, "t_start": t, "t_end": t + 5, "confidence": conf, "group": "x", "localization": {"channels": ["F3"]}, "metadata": {}, "evidence": []}


def res(pdr=10.0, delta=0.2, amp=20.0, events=(), p=0.1, age=40, minutes=20, sedatives=(), flags=(), borderline=False, **extra):
    return {"recording": {"patient": {"age_years": age}, "context": {"recording_setting": "routine", "sedatives": list(sedatives)}, "duration_s": minutes * 60.0, "quality": {"flags": list(flags)}},
            "record_summary": {"pdr_hz": pdr, "global_rel_delta": delta, "global_rel_theta": 0.2, "global_rel_alpha": 0.4, "robust_amplitude_uv": amp, "detectors_fired": []},
            "record_score": {"probability": p, "threshold": 0.2, "abnormal": p >= 0.2, "borderline": borderline, "decides": True},
            "report": {"impression": {"ru": "x", "uz": "x", "en": "x"}}, "events": list(events), "critical_findings": [], "review_findings": [], **extra}


def change(before, now, configs):
    now = copy.deepcopy(now)
    now["serial_comparison"] = {**compare(before["record_summary"], now["record_summary"], load_limits()), "prior_view": prior_view(before, configs.thresholds)}
    return build_change(now, configs.thresholds)


def said(c):
    return " ".join(n["ru"] for n in c["notes"])


def test_without_a_prior_recording_there_is_no_block(configs):
    assert build_change(res(), configs.thresholds) is None
    assert build_case(res(), load_dictionary(), configs.thresholds)["change"] is None


def test_values_side_by_side_and_only_a_large_change_is_marked(configs):
    c = change(res(), res(pdr=8.0, delta=0.25), configs)
    rows = {r["key"]: r for r in c["rows"]}
    assert (rows["pdr_hz"]["before"], rows["pdr_hz"]["now"], rows["pdr_hz"]["mark"]) == ("10", "8", True)
    assert (rows["global_rel_delta"]["before"], rows["global_rel_delta"]["now"], rows["global_rel_delta"]["mark"]) == ("20%", "25%", False)
    assert c["large"] is True and change(res(), res(), configs)["large"] is False


def test_a_rhythm_that_was_not_found_is_not_a_change(configs):
    r = {r["key"]: r for r in change(res(pdr=0.0), res(), configs)["rows"]}["pdr_hz"]
    assert r["before"] is None and r["mark"] is False


def test_findings_are_compared_as_the_page_shows_them(configs):
    c = change(res(events=[ev("focal_slowing")]), res(events=[ev("diffuse_slowing"), ev("diffuse_slowing", t=50), ev("wicket")]), configs)
    assert [x["code"] for x in c["now"]] == ["diffuse_slowing"] and [x["code"] for x in c["before"]] == ["focal_slowing"]      # weak marks are left out
    assert c["now"][0]["title"]["ru"] and c["now"][0]["title"]["en"]
    same = change(res(events=[ev("focal_slowing")]), res(events=[ev("focal_slowing", t=99)]), configs)
    assert same["now"] == same["before"] == [] and same["findings_compared"]


def test_both_conclusions_and_the_border(configs):
    c = change(res(p=0.6), res(p=0.1), configs)
    assert (c["verdict"]["before"], c["verdict"]["now"]) == ("abnormal", "normal") and "границ" not in said(c)
    assert "границ" in said(change(res(p=0.25, borderline=True), res(p=0.1), configs))
    assert "границ" not in said(change(res(p=0.1), res(p=0.1, borderline=True), configs))          # the same conclusion: nothing to explain


@pytest.mark.parametrize("before,now,word", [
    (dict(sedatives=["propofol"]), {}, "седатив"), ({}, dict(minutes=60), "длин"), ({}, dict(flags=["band_cut:delta_cut"]), "срез"),
    (dict(age=50), dict(age=40), "порядок"), (dict(montage_check={"suspect": True}), {}, "электрод")])
def test_what_makes_two_recordings_hard_to_compare_is_said(configs, before, now, word):
    assert word in said(change(res(**before), res(**now), configs)).lower()
    assert word not in said(change(res(), res(), configs)).lower()


def test_a_prior_recording_that_could_not_be_assessed(configs):
    c = change(res(minutes=2, p=0.6), res(events=[ev("diffuse_slowing")]), configs)
    assert c["verdict"] is None and not c["findings_compared"] and c["now"] == [] and "прошл" in said(c).lower()


def test_a_summary_alone_gives_the_numbers_only(configs):
    now = res(pdr=8.0)
    now["serial_comparison"] = compare(res()["record_summary"], now["record_summary"], load_limits())
    c = build_change(now, configs.thresholds)
    assert c["large"] and c["verdict"] is None and not c["findings_compared"]


def test_the_view_of_the_prior_recording_carries_nothing_personal(configs):
    r = res(events=[ev("focal_slowing")])
    r["recording"]["patient"]["name"] = "Иванов"
    r["recording"]["source_file"] = "/home/Ivanov.edf"
    text = json.dumps(prior_view(r, configs.thresholds), ensure_ascii=False)
    assert "Иванов" not in text and "Ivanov" not in text


def test_every_text_is_in_three_languages(configs):
    c = change(res(sedatives=["x"], age=50, montage_check={"suspect": True}, p=0.25, borderline=True), res(minutes=60, flags=["band_cut:delta_cut"]), configs)
    assert len(c["notes"]) >= 5 and all(n[g] for n in c["notes"] for g in ("ru", "uz", "en"))
    for g in ("ru", "uz", "en"):
        L = ui_texts()[g]
        assert all(L["chg"][k] for k in ("h", "was", "now", "mark", "large", "calm", "onlynow", "onlybefore", "same", "verdict", "normal", "abnormal", "note", "none")) and all(L["chg"]["q_" + r["key"]] for r in c["rows"])


def test_the_command_puts_it_on_the_page(demo_edf, tmp_path):
    from neurolens.cli import main

    assert main(["analyze", str(demo_edf), "--age", "55", "--setting", "routine", "--provider", "deterministic", "--out", str(tmp_path / "a")]) == 0
    assert '"change": null' in (tmp_path / "a/case.html").read_text(encoding="utf-8")
    main(["analyze", str(demo_edf), "--age", "56", "--setting", "routine", "--provider", "deterministic", "--out", str(tmp_path / "b"), "--prior", str(tmp_path / "a/result.json")])
    page = (tmp_path / "b/case.html").read_text(encoding="utf-8")
    assert '"change": {"rows"' in page and "Что изменилось с прошлой ЭЭГ" in page
