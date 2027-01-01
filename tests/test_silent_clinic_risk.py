"""Increment 223: silent electrodes in the symptom matching and in the 2HELPS2B block."""
from pathlib import Path

from neurolens.layer5_reasoning.clinico_eeg import clinico_eeg
from neurolens.outputs.case_dictionary import load_dictionary, load_risk
from neurolens.outputs.case_model import build_case
from neurolens.outputs.seizure_risk import build_risk
from test_case_model import result

W = lambda r, s: [{"region": r, "side": s}]  # noqa: E731


def test_failed_marks_alone_are_not_an_unexplained_finding():
    ev = [{"code": "spike", "conf": .8, "where": W("frontal", "R")}, {"code": "spike", "conf": .8, "where": W("frontal", "L")}]
    r = clinico_eeg(["слабость правой руки"], ev)
    assert r["rows"][0]["verdict"] == "weak" and r["unexplained"] == []
    real = clinico_eeg(["слабость правой руки"], [{"code": "focal_slowing", "conf": .9, "where": W("occipital", "R")}])
    assert real["unexplained"][0]["region"] == "occipital"


def test_a_mark_on_silent_electrodes_supports_no_symptom():
    ev = [{"code": "focal_slowing", "conf": .9, "where": W("central", "L"), "silent": "own"}]
    asym = {"C3-C4": {"flag": "right>left"}}
    good, bad = clinico_eeg(["слабость правой руки"], [{**ev[0], "silent": None}]), clinico_eeg(["слабость правой руки"], ev, asym, silent=["C3", "F3", "F7", "Fp1"])
    assert good["rows"][0]["verdict"] == "supports" and bad["rows"][0]["verdict"] == "no_eeg_correlate"
    assert "молчали" in bad["rows"][0]["note"] and "молчали" not in good["rows"][0]["note"]


def test_risk_block_tells_about_silent_electrodes(configs):
    r = result()
    case = build_case(r, load_dictionary(), configs.thresholds)
    assert build_risk(case, r, load_risk())["silent"] == 0
    r["electrodes"] = {"silent": ["F3", "C3", "P3", "O1"], "unreliable": 0}
    risk = build_risk(build_case(r, load_dictionary(), configs.thresholds), r, load_risk())
    assert risk["silent"] == 4 and all(risk["text"]["silent"][g] for g in ("ru", "uz", "en")) and "«нет»" in risk["text"]["silent"]["ru"]
    page = (Path(__file__).resolve().parents[1] / "src/neurolens/outputs/case_page.html").read_text(encoding="utf-8")
    assert "if(R.silent)body" in page and "...(R.silent?" in page, "before the questions and next to the result"


def test_evidence_is_told_in_words():
    """Increment 225: «лобная L: spike×4» was shown to the physician."""
    row = clinico_eeg(["слабость правой руки"], [{"code": "spike", "conf": .8, "where": W("frontal", "L")}] * 4)["rows"][0]
    assert row["evidence"] and "spike" not in row["evidence"][0] and "слева" in row["evidence"][0] and "4" in row["evidence"][0]
    weak = clinico_eeg(["гемианопсия справа"], [], {"O1-O2": {"flag": "right>left"}})["rows"][0]
    assert "alpha_lower" not in weak["evidence"][0] and "альфа" in weak["evidence"][0]
