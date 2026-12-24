from pathlib import Path

from neurolens.layer4_detect.base import LABELS
from neurolens.outputs.case_dictionary import RELIABILITY, load_dictionary

FIELDS = ("title", "plain", "not_means", "ask_neurologist", "term", "principle")


def test_every_adult_code_is_explained_in_both_languages():
    d = load_dictionary()
    assert d["reviewed_by_doctor"] is False and d["uz_reviewed"] is False and d["en_reviewed"] is False
    adult = {c for c in LABELS if not c.startswith("neonatal_")}
    assert set(d["entries"]) == adult
    for code, e in d["entries"].items():
        for f in FIELDS:
            assert e[f]["ru"].strip() and e[f]["uz"].strip(), (code, f)
        assert e["reliability"] in RELIABILITY, code
        if e["reliability"] == "not_checked":
            assert e["evidence"] is None, code
        else:
            assert (Path(__file__).resolve().parents[1] / e["evidence"]).exists(), code
    assert d["entries"]["spike"]["reliability"] == "failed"
    for code in ("lpds", "gpds", "bipds"):                         # increment 156: checked on imitations only, no labelled recordings
        assert d["entries"][code]["reliability"] == "not_checked", code


def test_seizure_detectors_are_not_checked_on_routine_eeg():
    """The page is shown for routine EEG only; the seizure check (increment 11) was on long-term recordings."""
    d = load_dictionary()["entries"]
    for code in ("ictal_ml", "ictal_rhythm"):
        assert d[code]["reliability"] == "not_checked" and "длительных" in d[code]["not_means"]["ru"]
