import json

from neurolens.layer5_reasoning.clinico_eeg import clinico_eeg, eeg_findings, load_kb


def ev(code, region, side, conf=0.8):
    return {"code": code, "conf": conf, "where": [{"ch": "x", "region": region, "side": side}]}


def row(res, i=0):
    return res["rows"][i]


def test_contralateral_motor_deficit_supports_and_mirror_discords():
    left_temporal_central = [ev("focal_slowing", "central", "L")]
    assert row(clinico_eeg(["слабость в правой руке"], left_temporal_central))["verdict"] == "supports"
    assert row(clinico_eeg(["слабость в левой руке"], left_temporal_central))["verdict"] == "discordant"   # mirrored
    assert row(clinico_eeg(["right arm weakness"], [ev("focal_slowing", "central", "R")]))["verdict"] == "discordant"


def test_mirror_symmetry_for_every_lateralised_entry():
    for k in load_kb():
        if k.get("lateral") != "contralateral":
            continue
        reg = k["regions"][0]
        word = k["stems"][0]
        a = clinico_eeg([f"{word} справа"], [ev("focal_slowing", reg, "L")])["rows"][0]["verdict"]
        b = clinico_eeg([f"{word} слева"], [ev("focal_slowing", reg, "R")])["rows"][0]["verdict"]
        assert a == b == "supports", k["id"]


def test_dominant_hemisphere_follows_handedness():
    evs = [ev("focal_slowing", "temporal", "L")]
    assert row(clinico_eeg(["афазия"], evs))["verdict"] == "supports"
    assert row(clinico_eeg(["афазия"], evs, handedness="left"))["verdict"] == "discordant"


def test_side_unknown_no_correlate_unrecognised_and_unexplained():
    r = clinico_eeg(["гемипарез", "тошнота", "дежавю"], [ev("spike", "central", "L"), ev("spike", "occipital", "R"), ev("focal_slowing", "occipital", "R")])
    assert r["rows"][0]["verdict"] == "side_unknown"
    assert r["rows"][1]["verdict"] == "unrecognised"
    assert r["rows"][2]["verdict"] == "no_eeg_correlate"
    # increment 223: sharp-wave marks of the failed search alone are no finding that the clinic should explain
    assert r["unexplained"] == [{"region": "occipital", "side": "R", "codes": {"focal_slowing": 1}}]
    assert "не диагноз" in r["limits"] and clinico_eeg([], []) is None


def test_diffuse_and_weak_asymmetry_and_confidence_filter():
    assert row(clinico_eeg(["спутанность сознания"], [{"code": "diffuse_slowing", "conf": 0.9}]))["verdict"] == "supports"
    assert row(clinico_eeg(["спутанность"], []))["verdict"] == "no_eeg_correlate"
    f = eeg_findings([], {"O1-O2": {"flag": "right>left"}})
    assert f and f[0]["side"] == "L" and f[0]["kind"] == "alpha_asymmetry"
    assert row(clinico_eeg(["гемианопсия справа"], [], {"O1-O2": {"flag": "right>left"}}))["verdict"] == "weak"
    assert eeg_findings([ev("spike", "frontal", "L", conf=0.2)], min_conf=0.5) == []


def test_page_panel_escapes_and_cli_flag(tmp_path):
    import numpy as np
    from neurolens.layer3_features.regional import STANDARD_1020
    from neurolens.outputs.regional_view import build_view, render_html
    ch = list(STANDARD_1020); x = np.random.default_rng(1).standard_normal((len(ch), 200 * 40)) * 5
    res = clinico_eeg(["<img src=x onerror=alert(1)> афазия"], [ev("spike", "temporal", "L")])
    html = render_html(build_view(x, ch, 200.0, {"clinico_eeg": res}))
    assert "<img src=x" not in html and "V.clinical" in html
    from neurolens.cli import build_parser  # noqa: F401  (parser exposes the flags)


def test_focal_codes_are_codes_the_detectors_emit():
    """A periodic or ictal finding must reach the correlation (the old list had 'lpd' and 'ictal', which no detector emits)."""
    from neurolens.layer4_detect.base import LABELS
    from neurolens.layer5_reasoning.clinico_eeg import FOCAL_CODES

    assert set(FOCAL_CODES) <= set(LABELS)
    assert row(clinico_eeg(["афазия"], [ev("lpds", "temporal", "L")], handedness="right"))["verdict"] == "supports"
