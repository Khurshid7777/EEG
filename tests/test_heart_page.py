"""Heart rate on the case page (increment 163): only near suspected seizures, never changes the conclusion."""
import json

import numpy as np
import pytest

from neurolens.outputs.case_page import _heart, write_case
from neurolens.outputs.case_dictionary import ui_texts

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def event(code, t, side="F3", **kw):
    return {"code": code, "t_start": t, "t_end": t + 30, "channels": [side], "confidence": .8, "group": "ictal", **kw}


def heart(*marks):
    return {"bin_s": 5.0, "t0": 2.5, "lo": [70, None, 71], "hi": [75, None, 120], "readable": .67, "median": 73,
            "marks": [{"code": c, "t0": t, "state": s, "before": b, "peak": p} for c, t, s, b, p in marks]}


MARKS = [("ictal_ml", 100.0, "rise", 70, 95), ("ictal_ml", 300.0, "rise", 72, 130), ("ictal_ml", 500.0, "steady", 70, 80), ("ictal_ml", 700.0, "unreadable", None, None)]


def test_counts_and_the_largest_rise():
    res = {"events": [event("ictal_ml", m[1]) for m in MARKS] + [event("ictal_ml", 100.0, "F4")]}
    f = {"code": "ictal_ml", "side": "L"}
    assert _heart(res, {"heart": heart(*MARKS)}, f) == {"rise": 2, "judged": 3, "unreadable": 1, "before": 72, "peak": 130, "t0": 300.0}
    assert _heart(res, {"heart": heart(*MARKS)}, {"code": "ictal_ml", "side": "R"})["judged"] == 1


def test_nothing_without_an_ecg_or_for_other_findings():
    res = {"events": [event("ictal_ml", 100.0), event("spike", 100.0)]}
    assert _heart(res, {"heart": None}, {"code": "ictal_ml", "side": "L"}) is None
    assert _heart(res, None, {"code": "ictal_ml", "side": "L"}) is None
    assert _heart(res, {"heart": heart(*MARKS)}, {"code": "spike", "side": "L"}) is None


@pytest.mark.parametrize("with_heart", [True, False])
def test_page_gets_the_row_and_the_conclusion_stays(tmp_path, configs, with_heart):
    res = {"recording": {"duration_s": 900, "patient": {"age_years": 40}}, "events": [event("ictal_ml", 100.0)],
           "report": {"impression": {"ru": "Заключение", "uz": "Xulosa", "en": "Conclusion"}}}
    view = {"record": {"win_s": 10}, "channels_series": {}, "heart": heart(*MARKS) if with_heart else None}
    try:
        html = write_case(tmp_path, res, view, configs.thresholds).read_text(encoding="utf-8")
    except KeyError as exc:                                                     # the map needs more of the view than this test gives
        pytest.fail(f"case page needs {exc}")
    case = json.loads(html.split("const C=", 1)[1].split(";\n", 1)[0])
    assert (case["heart"] is not None) == with_heart and case["verdict"]["ru"] == "Заключение"
    if with_heart:
        assert "marks" not in case["heart"] and case["findings"][0]["heart"]["rise"] == 1


def test_numbers_on_the_page_are_the_measured_ones():
    r = json.loads((ROOT / "docs/increment163_assess2.json").read_text(encoding="utf-8"))
    new = json.loads((ROOT / "docs/increment167_assess.json").read_text(encoding="utf-8"))["S3_seizures"]       # 125 new patients
    want = [new["yes"], new["n"], new["patients"], r["E4"]["at_false"]["yes"], r["E4"]["at_false"]["n"]]
    for g, text in ((g, t["hrchk"]) for g, t in ui_texts().items()):
        assert sorted(int(v) for v in __import__("re").findall(r"\d+", text)) == sorted(want), g


def test_a_missing_rise_is_never_called_reassuring():
    for g, word in (("ru", "не исключает"), ("uz", "inkor etmaydi"), ("en", "does not rule out")):
        assert word in ui_texts()[g]["hrno"]
