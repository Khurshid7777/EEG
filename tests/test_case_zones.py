from neurolens.outputs.case_dictionary import load_zones
from test_case_model import case, event


def test_zones_follow_the_electrodes_without_cross_products(configs):
    f = case(configs, events=[event(ch=("F3",)), event(ch=("T4",))])["findings"]
    assert sorted(z for x in f for z in x["zones"]) == ["frontal_L", "temporal_R"]


def test_generalised_and_midline_get_no_side(configs):
    g = case(configs, events=[event("grda", ch=("F3", "C4", "P3", "O2"), group="periodic", lat="generalized")])["findings"][0]
    assert g["whole_head"] and g["zones"] == []
    m = case(configs, events=[event(ch=("Cz",))])["findings"][0]
    assert m["zones"] == [] and m["midline"] == ["central"] and not m["whole_head"]


def test_times_are_capped(configs):
    f = case(configs, events=[event(t=float(i)) for i in range(500)])["findings"][0]
    assert len(f["times"]) == 200 and f["n"] == 500


def test_every_zone_has_both_languages():
    z = load_zones()["zones"]
    assert len(z) == 10 and all(z[k][f][lang] for k in z for f in ("name", "does") for lang in ("ru", "uz"))
    assert "доминантн" in z["temporal_L"]["does"]["ru"]
