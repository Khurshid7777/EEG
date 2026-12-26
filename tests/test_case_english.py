"""Every text of the case page exists in English, and nothing is silently missing."""
import re
import sys
from pathlib import Path

import pytest

from neurolens.contracts.signal import ClinicalContext, PatientInfo
from neurolens.contracts.report import Bilingual
from neurolens.layer4_detect.base import LABELS, LABELS_EN
from neurolens.outputs.case_dictionary import load_bedside, load_centers, load_dictionary, load_risk, load_ui, load_zones, ui_texts
from neurolens.outputs.case_model import build_case
from neurolens.outputs.case_page import write_case
from neurolens.pipeline import Pipeline
from test_case_model import event, result

ROOT = Path(__file__).resolve().parents[1]
CYRILLIC = re.compile("[А-Яа-яЁё]")


def leaves(x, path=""):
    if isinstance(x, dict) and "ru" in x:
        yield path, x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")


@pytest.mark.parametrize("load", [load_dictionary, load_zones, load_centers, load_bedside, load_ui, load_risk])
def test_every_text_has_english(load):
    found = list(leaves(load()))
    assert len(found) >= 20
    for path, x in found:
        assert set(x) == {"ru", "uz", "en"}, path
        assert x["en"].strip() and not CYRILLIC.search(x["en"]), path
        assert ("{opp}" in x["en"]) == ("{opp}" in x["ru"]), path
        assert re.findall(r"\d+", x["en"].replace("3D", "")) == re.findall(r"\d+", x["ru"]), (path, "numbers differ")


def test_page_texts_have_the_same_keys():
    t = ui_texts()
    assert set(t) == {"ru", "uz", "en"}
    shape = lambda x: {k: shape(v) for k, v in x.items()} if isinstance(x, dict) else None
    assert shape(t["ru"]) == shape(t["en"]) == shape(t["uz"])


def test_every_label_the_page_uses_exists():
    """Three headings once vanished unnoticed: the page printed nothing where a label was missing."""
    html = (ROOT / "src/neurolens/outputs/case_page.html").read_text(encoding="utf-8")
    used = set(re.findall(r"\bL\.([a-z]\w*)", html)) | {"wh", "unpl"}
    assert used == set(ui_texts()["ru"]), used ^ set(ui_texts()["ru"])


def test_every_event_code_has_an_english_name():
    assert set(LABELS_EN) == set(LABELS) and not any(CYRILLIC.search(v) for v in LABELS_EN.values())


def test_every_rule_has_an_english_effect(configs):
    for r in configs.rule_base.chains:
        assert r.effect_en and not CYRILLIC.search(r.effect_en), r.id


def test_every_alarm_has_english():
    sys.path.insert(0, str(ROOT / "scripts"))
    from dictionary_review_sheet import alarm_samples

    found = alarm_samples()
    assert {f.code for f in found} >= {"ongoing_seizure", "seizure_candidate", "status_epilepticus_suspected", "status_criteria_by_candidates",
                                       "burst_suppression", "iic_lpds", "high_seizure_burden", "seizure_review", "periodic_discharges", "periodic_review"}
    for f in found:
        assert f.text.en and not CYRILLIC.search(f.text.en), f.code
        assert re.findall(r"\d+", f.text.en) == re.findall(r"\d+", f.text.ru), f.code


@pytest.mark.parametrize("physiology", ["pathologic", "uncertain"])
def test_a_long_conclusion_names_every_finding(physiology):
    """The list was cut at 400 characters, sometimes in mid-word, so the last findings vanished."""
    from neurolens.layer6_interpret.deterministic_provider import impression_text

    names = [f"{i:02d} " + "x" * 60 for i in range(12)]
    out = impression_text([{"physiology": physiology, "kind": "event", "label_ru": n, "label_uz": n, "label_en": n} for n in names])
    for text in (out.ru, out.uz, out.en):
        assert all(n in text for n in names)


def _imp():
    return Bilingual(ru="Заключение: r.", uz="Xulosa: u.", en="Conclusion: e.")


@pytest.mark.parametrize("p, age", [(0.99, 40), (0.01, 40), (0.5, 40)])
@pytest.mark.parametrize("abnormal", [True, False])
@pytest.mark.parametrize("patho", [[], ["evt:lpds"]])
def test_record_score_keeps_english_in_every_branch(configs, p, age, abnormal, patho):
    from types import SimpleNamespace

    from neurolens.pipeline.pipeline import _impression_with_validation, apply_record_score

    icfg = configs.impression.model_copy(update={"record_model_decides": True})
    if patho:
        patho = sorted(icfg.record_model_cannot_clear)[:1]
    rep = SimpleNamespace(impression=_imp())
    why = [{"label_ru": "частота ЗДР", "label_uz": "ZDR chastotasi", "label_en": "PDR frequency"}]
    apply_record_score(rep, {"age_years": age, "impression_abnormal": abnormal, "pathologic_nodes": patho}, p, icfg, why)
    for decided in (True, False, None):
        out = _impression_with_validation(rep.impression, icfg, decided)
        assert out.en.startswith("Conclusion: ") and out.en.count("Conclusion") == 1 and not CYRILLIC.search(out.en)
        assert re.findall(r"\d+\.\d+", out.en) == re.findall(r"\d+\.\d+", out.ru)


def test_a_text_without_english_stays_without_it(configs):
    """An external model writes no English: the page must get None and fall back, not half a sentence."""
    from neurolens.pipeline.pipeline import _impression_with_validation

    assert _impression_with_validation(Bilingual(ru="Заключение: r.", uz="Xulosa: u."), configs.impression, True).en is None


def test_real_run_has_an_english_conclusion_and_basis(demo_edf, configs, tmp_path):
    pipe = Pipeline(config=configs, provider_pref="deterministic")
    res = pipe.analyze_file(demo_edf, patient=PatientInfo(age_years=55), context=ClinicalContext(recording_setting="routine"))
    c = build_case(res.result_json, load_dictionary(), configs.thresholds)
    assert c["verdict"]["en"].startswith("Conclusion: ") and not CYRILLIC.search(c["verdict"]["en"])
    assert c["verdict_basis"]["en"].startswith("(") and not CYRILLIC.search(c["verdict_basis"]["en"])
    assert "(" + c["verdict_basis"]["ru"][1:4] not in c["verdict"]["ru"]
    for f in c["critical"]:
        assert f["text"]["en"]


def test_model_texts_have_english(configs):
    for kw in ({"age": 9}, {"age": None}, {"pma": 38}, {"duration": 4200.0}, {"flags": ["amplitude_implausible:0.1uV"]},
               {"flags": ["insufficient_eeg_channels:3"]}, {"flags": ["digitized_from_image"]}, {},
               {"events": [event(conf=0.1)]}, {"events": [event(artefact=True), event("unknown_code")]}):
        r = result(**kw)
        r["montage_check"], r["regional"] = {"suspect": True}, {"artefact_window_fraction": 0.9}
        r["report"]["impression"]["en"] = "Conclusion: x."
        c = build_case(r, load_dictionary(), configs.thresholds)
        for path, x in leaves({k: v for k, v in c.items() if k != "clinic"}):
            assert x.get("en"), (kw, path)


def test_old_result_without_english_still_makes_a_page(configs, tmp_path):
    html = write_case(tmp_path, result(events=[event()]), None, configs.thresholds).read_text(encoding="utf-8")
    assert '"verdict": {"ru": "Заключение: x.", "uz": "Xulosa: x.", "en": null}' in html
    assert "no English version" in html


def test_english_review_sheet_holds_every_text(tmp_path):
    import docx
    import subprocess

    out = tmp_path / "en.docx"
    subprocess.run([sys.executable, str(ROOT / "scripts/dictionary_review_sheet.py"), "--lang", "en", str(out)], check=True)
    d = docx.Document(str(out))
    text = "\n".join([p.text for p in d.paragraphs] + [c.text for t in d.tables for r in t.rows for c in r.cells])
    for load in (load_dictionary, load_zones, load_centers, load_bedside, load_ui, load_risk):
        for path, x in leaves(load()):
            assert x["en"].replace("{opp}", "right") in text and x["ru"].replace("{opp}", "правой") in text, path
    assert not any(CYRILLIC.search(p.text) for p in d.paragraphs)
