import numpy as np

from neurolens.layer3_features.regional import STANDARD_1020
from neurolens.layer5_reasoning.atlas import check_record, expected_for, load_atlas
from neurolens.outputs.regional_view import build_view, render_html


def _view(age=30.0, pdr_hz=10.0, secs=120, fs=200.0, proc=None, sleep=None):
    rng = np.random.default_rng(3)
    t = np.arange(int(secs * fs)) / fs
    ch = list(STANDARD_1020)
    x = 5 * rng.standard_normal((len(ch), t.size))
    for c in ("O1", "O2"):
        x[ch.index(c)] += 20 * np.sin(2 * np.pi * pdr_hz * t)
    rj = {"procedures": proc, "sleep_staging": sleep} if (proc or sleep) else {}
    return build_view(x, ch, fs, rj, age_years=age)


def row(v, i):
    return {r["id"]: r for r in v["atlas"]["check"]["rows"]}[i]


def test_atlas_rows_are_well_formed_and_age_selects():
    ids = [e["id"] for e in load_atlas()]
    assert len(ids) == len(set(ids)) and all(e["expect_ru"] and e["pitfall_ru"] for e in load_atlas())
    a = {e["id"] for e in expected_for(30)}
    assert "pdr_adult" in a and "pdr_child_school" not in a and "older" not in a
    assert "pdr_child_school" in {e["id"] for e in expected_for(8)} and "older" in {e["id"] for e in expected_for(70)}
    assert {e["id"] for e in expected_for(None, 30.0)} == {"neo_preterm"}      # PMA 30 -> preterm row only


def test_pdr_checked_against_age_band_with_exact_values():
    proc = {"ec_pdr_hz": 10.0, "reactive": True, "alpha_attenuation": 0.6, "intervals_s": {}}
    r = row(_view(30, proc=proc), "pdr_age_band")
    assert r["status"] == "consistent" and r["observed"] == "ЗДР 10.00 Гц" and "8–13" in r["expected"]
    assert row(_view(30, proc={"ec_pdr_hz": 6.5, "reactive": False, "intervals_s": {}}), "pdr_age_band")["status"] == "deviates"
    # the same 6.5 Hz is within the toddler band (5-9 Hz)
    assert row(_view(1.5, proc={"ec_pdr_hz": 6.5, "reactive": True, "intervals_s": {}}), "pdr_age_band")["status"] == "consistent"
    assert row(_view(30, proc={"ec_pdr_hz": 10.0, "reactive": False, "intervals_s": {}}), "alpha_reactivity")["status"] == "deviates"
    assert row(_view(30), "pdr_age_band")["status"] == "not_assessable"


def test_posterior_dominance_and_sleep_not_assessable():
    v = _view(30)
    assert row(v, "posterior_alpha_dominance")["status"] == "consistent"
    assert "затылок" in row(v, "posterior_alpha_dominance")["observed"]
    hyp = ["N3"] * 4 + ["W"] * 0
    vs = _view(30, sleep={"hypnogram": hyp})
    assert row(vs, "posterior_alpha_dominance")["status"] == "not_assessable"
    assert row(vs, "sleep_frontal_delta")["status"] in ("consistent", "deviates")


def test_neonate_has_no_checks_and_page_panel_renders():
    from neurolens.outputs.regional_view import build_view as bv
    rng = np.random.default_rng(1)
    ch = list(STANDARD_1020)
    x = 5 * rng.standard_normal((len(ch), 200 * 30))
    nv = bv(x, ch, 200.0, {}, pma_weeks=34.0)
    assert nv["atlas"]["check"]["rows"] == [] and {e["id"] for e in nv["atlas"]["expected"]} == {"neo_late"}
    html = render_html(_view(30))
    assert "V.atlas" in html


def test_asymmetry_outside_corridor_is_only_an_observation():
    from neurolens.layer5_reasoning.atlas import check_record
    view = {"asymmetry_record": {"O1-O2": {"ai": 0.9, "low": -0.3, "high": 0.3, "flag": "right>left"},
                                 "C3-C4": {"ai": 0.0, "low": -0.3, "high": 0.3, "flag": None}}}
    r = {x["id"]: x for x in check_record(view, 30.0)["rows"]}["asymmetry_corridor"]
    assert r["status"] == "observation" and "O1-O2: AI +0.90" in r["observed"] and "42 %" in r["note"]


def test_teaching_data_and_mode_in_page():
    v = _view(30)
    t = v["teaching"]
    assert set(t["cards"]) == {"frontal", "central", "temporal", "parietal", "occipital"} and t["review_status"] == "unreviewed"
    assert all(c["function_ru"] and c["traps_ru"] for c in t["cards"].values()) and t["diffuse"]["traps_ru"]
    assert {"pdr_adult", "n3_frontal", "rem"} <= {e["id"] for e in t["expected_all"]}      # all states for an adult
    html = render_html(v)
    assert "teachRender" in html and "stateOfWindow" in html


def test_mechanism_cards_are_complete_and_label_their_evidence():
    v = _view(30)
    cards = v["teaching"]["mechanisms"]
    ids = [c["id"] for c in cards]
    assert len(ids) == len(set(ids)) >= 10 and {"alpha_reactivity", "sleep_spindles", "focal_slowing", "common_alpha", "sharp_change"} <= set(ids)
    for c in cards:
        assert all(c[k] for k in ("title_ru", "tldr_ru", "mechanism_ru", "see_ru", "not_ru", "ours_ru"))
        assert c["evidence"] in ("confirmed_by_us", "textbook", "not_established")
        assert isinstance(c["nodes"], list)
        if c["evidence"] == "confirmed_by_us":
            assert "инкр." in c["ours_ru"] and any(ch.isdigit() for ch in c["ours_ru"])           # a confirmed card must cite the measured result
    assert next(c for c in cards if c["id"] == "focal_slowing")["evidence"] == "not_established"      # side by power was not confirmed
