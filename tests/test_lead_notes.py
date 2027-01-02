"""Increment 236: the warnings of the case page stand in the protocol and in the PDF too, in the same words (docs/increment236_protocol.md)."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hunt_false_calm_case as h  # noqa: E402
from test_outputs_agree import head, run  # noqa: E402

from neurolens.contracts.signal import ClinicalContext  # noqa: E402
from neurolens.outputs.case_dictionary import load_dictionary  # noqa: E402
from neurolens.outputs.case_model import TEXT, build_case, lead_notes  # noqa: E402

@pytest.fixture(autouse=True)
def read_once(monkeypatch):
    """The dictionaries are read from disk once, not for each of the 595 states."""
    from functools import lru_cache

    from neurolens.outputs import case_dictionary as d

    for name in ("load_dictionary", "ui_texts"):
        monkeypatch.setattr(d, name, lru_cache(getattr(d, name)))


flat = lambda s: "".join(s.split())  # noqa: E731


@pytest.fixture
def pdf_said(monkeypatch):
    """Every paragraph that went into the PDF, in order (the server has no program that reads a PDF)."""
    from neurolens.outputs import pdf_report

    said, real = [], pdf_report.Paragraph
    monkeypatch.setattr(pdf_report, "Paragraph", lambda text, *a, **k: said.append(re.sub(r"<[^>]+>", "", text)) or real(text, *a, **k))
    return said


def test_the_same_words_as_on_the_page_in_every_state(configs):
    n, words = 0, load_dictionary()
    for code, conf, made in h.marks():
        for ch, _ in [({}, None), *h.SPOILED.values()]:
            r = h.result(made, ch)
            c, lead = build_case(r, words, configs.thresholds), lead_notes(r, configs.thresholds)
            page = [c[k] for k in ("focal_note", "half_note", "empty_first", "electrodes_first", "review_now", "nothing_urgent") if c[k]] + c["warnings"]
            said = [x["ru"] for x in lead["first"] + lead["state"] + lead["review"] + lead["calm"]]
            assert all(any(p["ru"] in s for s in said) for p in page), (code, ch)
            assert len(said) == len(set(said))
            assert bool(lead["side"]) == any(f["side_doubt"] for k in ("findings", "minor", "places") for f in c[k])
            n += 1
    assert n == 595


def test_a_weak_arm_and_a_dead_half_in_the_protocol_and_the_pdf(tmp_path, pdf_said):
    s = head("left6_flat")
    out, paths, _ = run(s.model_copy(update={"context": ClinicalContext(symptoms=["слабость правой руки"])}), tmp_path)
    for text in (Path(paths["protocol"]).read_text(encoding="utf-8"), " ".join(pdf_said[len(pdf_said) - 1 - pdf_said[::-1].index("Протокол ЭЭГ — NeuroLens"):])):
        t = flat(text)
        at = [t.index(flat(x)) for x in (TEXT["focal"]["ru"], TEXT["half_L"]["ru"], "не меньше половины записи молчали")]
        assert at == sorted(at)
        assert t.count(flat(TEXT["focal"]["ru"])) == 1 and t.count(flat("не меньше половины записи молчали")) == 1
        assert t.count(flat(TEXT["half_L"]["ru"])) == 2, "once on top, once with the conclusion"
        assert flat(TEXT["focal"]["uz"]) in t


def test_a_clean_recording_gets_only_the_plain_phrase(tmp_path, pdf_said):
    out, paths, case = run(head(), tmp_path)
    assert case["nothing_urgent"] is TEXT["nothing_urgent"]
    assert Path(paths["pdf"]).stat().st_size > 1000
    for text in (out.protocol_text, " ".join(pdf_said[len(pdf_said) - 1 - pdf_said[::-1].index("Протокол ЭЭГ — NeuroLens"):])):
        t = flat(text)
        assert t.count(flat(TEXT["nothing_urgent"]["ru"])) == 1 and flat(TEXT["focal"]["ru"]) not in t and "половинаголовы" not in t


@pytest.mark.parametrize("age", [6])
def test_a_child_stays_as_it_was(age, tmp_path):
    out, _, _ = run(head(age=age), tmp_path)
    assert TEXT["nothing_urgent"]["ru"] not in out.protocol_text and TEXT["nothing_urgent_weak"]["ru"] not in out.protocol_text


def test_the_stroke_warning_does_not_need_eight_electrodes(configs):
    """With two electrodes the map and the comparison with the complaint are not made; the warning was lost with them."""
    r = h.result({"events": []}, {"flags": ["insufficient_eeg_channels:2<4"]})
    r["recording"]["context"]["symptoms"] = ["слабость правой руки"]
    assert build_case(r, load_dictionary(), configs.thresholds)["focal_note"] is TEXT["focal"]
    r["recording"]["context"]["symptoms"] = ["нарушение памяти"]
    assert build_case(r, load_dictionary(), configs.thresholds)["focal_note"] is None
