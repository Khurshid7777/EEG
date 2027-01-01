import pytest

from neurolens.outputs.case_dictionary import load_dictionary
from neurolens.outputs.case_model import build_case


# a discharge the rules call pathologic (it recurs over the record); doubtful ones are in test_places_to_look.py
CONFIRMED = {"learned_ied_recurrent_count": 3, "learned_ied_recurrent_min": 2}


def event(code="spike", ch=("C3",), conf=0.8, t=10.0, group="ied", artefact=False, lat=None):
    return {"metadata": CONFIRMED if code == "spike" else {}, "code": code, "group": group, "confidence": conf, "t_start": t, "t_end": t + 1, "is_artifact_hypothesis": artefact,
            "localization": {"channels": list(ch), "lateralization": lat}}


def result(events=(), age=40, duration=1200.0, setting=None, flags=(), critical=(), symptoms=None, pma=None):
    r = {"recording": {"patient": {"age_years": age, "postmenstrual_age_weeks": pma}, "duration_s": duration,
                       "context": {"recording_setting": setting}, "quality": {"flags": list(flags)}},
         "events": list(events), "critical_findings": [{"code": c, "text": {"ru": c, "uz": c}} for c in critical],
         "report": {"impression": {"ru": "Заключение: x.", "uz": "Xulosa: x."}}}
    if symptoms is not None:
        r["clinico_eeg"] = symptoms
    return r


def case(configs, **kw):
    return build_case(result(**kw), load_dictionary(), configs.thresholds)


def test_child_is_unsupported_but_keeps_critical_findings(configs):
    c = case(configs, age=9, critical=["seizure_candidate"])
    assert not c["supported"] and c["critical"][0]["code"] == "seizure_candidate" and c["verdict"] is None and c["findings"] == []


def test_long_unknown_age_and_neonate_are_unsupported(configs):
    assert not case(configs, duration=4200.0)["supported"]
    assert case(configs, duration=4200.0, setting="routine")["supported"]
    assert not case(configs, age=None)["supported"]
    assert not case(configs, pma=38)["supported"]


def test_no_events_keeps_the_verdict(configs):
    c = case(configs)
    assert c["supported"] and c["findings"] == [] and c["verdict"]["ru"] == "Заключение: x."


def test_implausible_amplitude_blocks_the_verdict(configs):
    c = case(configs, flags=["amplitude_implausible:0.1uV"])
    assert c["verdict"] is None and c["blocked_reason"]


def test_generalized_event_gets_no_side(configs):
    c = case(configs, events=[event("diffuse_slowing", ch=(), group="background", lat="generalized")])
    assert c["findings"][0]["side"] == "none"


def test_many_events_group_into_one(configs):
    c = case(configs, events=[event(t=i) for i in range(300)])
    assert len(c["findings"]) == 1 and c["findings"][0]["n"] == 300 and c["findings"][0]["side"] == "L"
    assert c["findings"][0]["reliability"] == "failed"


def test_weak_and_benign_go_to_minor_but_periodic_stays(configs):
    c = case(configs, events=[event(conf=0.2), event("wicket", group="variant"), event("lpds", conf=0.2, group="periodic")])
    assert [f["code"] for f in c["findings"]] == ["lpds"]
    assert sorted(f["code"] for f in c["minor"]) == ["spike", "wicket"]


def test_unknown_code_is_listed_without_entry(configs):
    f = case(configs, events=[event("new_thing")])["findings"][0]
    assert f["entry"] is None and f["reliability"] == "not_checked" and f["title"]["ru"] == "new_thing"


def test_artefacts_and_montage_are_warnings(configs):
    r = result(events=[event(artefact=True)], flags=["digitized_from_image"])
    r["montage_check"] = {"suspect": True}
    c = build_case(r, load_dictionary(), configs.thresholds)
    assert c["findings"] == [] and len(c["warnings"]) == 3


def test_unexplained_symptoms(configs):
    cl = {"rows": [{"symptom": "a", "verdict": "supports"}, {"symptom": "b", "verdict": "no_eeg_correlate"}]}
    assert case(configs, symptoms=cl)["unexplained_symptoms"] == ["b"]


def test_verdict_statistics_are_kept_apart_from_the_verdict(configs):
    r = result()
    r["report"]["impression"] = {"ru": "Заключение: y. (Разделение «норма/отклонения»: 0.72.)", "uz": "Xulosa: y. (Rutin EEGda 0.72.)"}
    c = build_case(r, load_dictionary(), configs.thresholds)
    assert c["verdict"] == {"ru": "Заключение: y.", "uz": "Xulosa: y.", "en": None}
    assert c["verdict_basis"]["ru"].startswith("(Разделение") and c["verdict_basis"]["uz"].startswith("(Rutin")


def band(configs, flag, events=()):
    c = case(configs, flags=[flag] if flag else [], events=events)
    return " | ".join(w["ru"] for w in c["warnings"])


def test_what_the_device_cut_is_said_on_the_page(configs):      # increment 169
    assert band(configs, None) == ""
    assert "медленнее 1 Гц" in band(configs, "band_cut:slow_weak") and "пропущено" in band(configs, "band_cut:slow_weak")
    mark = [event("ictal_ml", group="ictal")]
    assert "выше 40 Гц" in band(configs, "band_cut:fast_weak", mark) and "может быть ложной" in band(configs, "band_cut:fast_weak", mark)
    # increment 170: propofol gives the same spectrum in 8 healthy people of 20, so a device is not the only possible cause
    assert "действие седативных" in band(configs, "band_cut:fast_weak", mark)
    assert band(configs, "band_cut:fast_weak") == ""                     # no seizure-like mark: nothing that could be false
    assert "выше 40 Гц" not in band(configs, "band_cut:slow_weak,fast_weak")
    both = band(configs, "band_cut:slow_weak,fast_weak", mark)
    assert "медленнее 1 Гц" in both and "выше 40 Гц" in both and "без фильтров" in both
    c = case(configs, flags=["band_cut:slow_weak"])
    assert all(w["uz"] and w["en"] for w in c["warnings"])


def test_the_stronger_cut_replaces_the_milder_one(configs):
    low, high = band(configs, "band_cut:slow_weak,delta_cut"), band(configs, "band_cut:fast_weak,beta_cut", [event("ictal_ml", group="ictal")])
    assert "медленнее 4 Гц" in low and "медленнее 1 Гц" not in low
    assert "выше 20 Гц" in high and "выше 40 Гц" not in high


@pytest.mark.parametrize("cut", ["delta_cut", "beta_cut"])
def test_no_conclusion_is_shown_after_a_strong_cut(configs, cut):
    c = case(configs, flags=[f"band_cut:{cut}"], critical=["seizure_candidate"])
    assert c["verdict"] is None and c["verdict_basis"] is None
    assert "Заключение не выводится" in c["blocked_reason"]["ru"] and c["blocked_reason"]["uz"] and c["blocked_reason"]["en"]
    assert c["critical"][0]["code"] == "seizure_candidate"              # an alert is never hidden


def test_a_mild_cut_keeps_the_conclusion(configs):
    c = case(configs, flags=["band_cut:slow_weak,fast_weak"])
    assert c["blocked_reason"] is None and c["verdict"]["ru"] == "Заключение: x."


def test_stated_sedatives_are_named_next_to_the_conclusion(configs):
    r = result()
    assert build_case(r, load_dictionary(), configs.thresholds)["warnings"] == []
    r["recording"]["context"]["sedatives"] = ["propofol"]
    (w,) = build_case(r, load_dictionary(), configs.thresholds)["warnings"]
    assert w["ru"].startswith("Указаны седативные препараты") and "3 здоровых из 20" in w["ru"] and "замедление" in w["ru"]
    assert "20" in w["uz"] and "3 of 20" in w["en"]


def test_the_electrode_swap_warning_says_it_is_often_false_under_sedatives(configs):
    r = result()
    r["montage_check"] = {"suspect": True}                       # increment 170: 14 of 20 healthy under propofol, 0 of 20 awake
    (awake,) = build_case(r, load_dictionary(), configs.thresholds)["warnings"]
    assert "перепутаны подписи" in awake["ru"] and "седативными" not in awake["ru"]          # increment 221: only where it applies
    r["recording"]["context"] = {**(r["recording"].get("context") or {}), "sedatives": ["propofol"]}
    w = build_case(r, load_dictionary(), configs.thresholds)["warnings"]
    assert any("перепутаны подписи" in x["ru"] for x in w)
    (w,) = [x for x in w if "14 из 20" in x["ru"]]
    assert "седативными" in w["ru"] and "14" in w["uz"] and "14 of 20" in w["en"]
