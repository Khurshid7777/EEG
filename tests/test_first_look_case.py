"""Increment 235, second part: what a neurologist without EEG training understood wrongly on the case page."""
from pathlib import Path

from neurolens.outputs.case_dictionary import load_dictionary, ui_texts
from neurolens.outputs.case_model import build_case
from neurolens.outputs.case_page import _curve
from test_case_model import event, result

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "src/neurolens/outputs/case_page.html").read_text(encoding="utf-8")
LEFT = ["Fp1", "F7", "F3", "T3", "C3", "T5", "P3", "O1"]


def case(configs, r, silent=(), swapped=False):
    return build_case({**r, "electrodes": {"silent": list(silent), "unreliable": 0}, "montage_check": {"suspect": swapped}}, load_dictionary(), configs.thresholds)


def test_a_dead_half_of_the_head_is_named_with_the_conclusion(configs):
    c = case(configs, result(), LEFT)
    assert "Левая половина" in c["half_note"]["ru"] and all(c["half_note"][g] for g in ("uz", "en"))
    assert "Правая половина" in case(configs, result(), ["Fp2", "F8", "F4", "T4", "C4", "T6"])["half_note"]["ru"]
    assert case(configs, result(), LEFT[:3])["half_note"] is None and case(configs, result(), ["Fp1", "F7", "F3", "Fp2", "F8"])["half_note"] is None
    assert PAGE.index("C.half_note") < PAGE.index("d.id='review'") < PAGE.index("el('div',t(C.verdict))")


def test_a_sudden_weakness_is_not_calmed_by_an_eeg(configs):
    row = lambda **k: {"rows": [{"symptom": "слабость правой руки", "kb": "motor_deficit", "verdict": "weak", **k}], "unexplained": []}  # noqa: E731
    yes = case(configs, result(symptoms=row(expected_regions=["central"])))
    assert "инсульт" in yes["focal_note"]["ru"] and "скорая" in yes["focal_note"]["ru"]
    assert case(configs, result(symptoms={"rows": [{"symptom": "спутанность", "kb": "confusion", "verdict": "supports"}], "unexplained": []}))["focal_note"] is None
    assert case(configs, result())["focal_note"] is None
    assert PAGE.index("C.focal_note") < PAGE.index("id='nothing-urgent'")


def test_a_seizure_like_place_says_when_it_cannot_wait(configs):
    r = {**result(), "review_findings": [{"code": "ictal_candidate", "text": {"ru": "x", "uz": "x"}}]}
    assert "сейчас" in case(configs, r)["review_now"]["ru"] and case(configs, result())["review_now"] is None


def test_a_doubtful_side_is_doubtful_in_every_place(configs):
    e = [event("focal_slowing", ch=("F4", "C4"), group="background", conf=.9)]
    plain, swapped, dead = case(configs, result(events=e)), case(configs, result(events=e), swapped=True), case(configs, result(events=e), LEFT)
    assert not plain["findings"][0]["side_doubt"] and swapped["findings"][0]["side_doubt"] and dead["findings"][0]["side_doubt"]
    both = case(configs, result(events=[event("diffuse_slowing", ch=(), group="background", lat="generalized")]), swapped=True)
    assert not both["findings"][0]["side_doubt"]
    assert PAGE.count("L.sidedoubt") >= 2


def test_the_times_stand_on_the_card_and_the_numbers_are_folded(configs):
    assert "L.when" in PAGE and PAGE.index("L.basisshort") < PAGE.index("t(C.verdict_basis)")
    t = ui_texts()
    assert all("when" in t[g] and "sidedoubt" in t[g] for g in ("ru", "uz", "en"))
    assert t["ru"]["verdict"]["weak"] == "не подтверждает и не опровергает"


def test_the_link_says_what_to_look_at():
    v = {"record": {"win_s": 10}, "raw": {"fs": 100, "segments": [{"t0": 30, "n": 3000}]}}
    f = {"whole_record": False, "t0_best": 42.5, "code": "lrda"}
    h = _curve(v, f)["href"]
    assert "w=4" in h and "r=1" in h and "at=42.5" in h and "code=lrda" in h
    js = (ROOT / "src/neurolens/outputs/regional_view.html").read_text(encoding="utf-8")
    assert "rawcame" in js and "case.html" in js and "rawsilent" in js


def test_the_brain_opens_on_the_side_of_the_chosen_zone():
    """A finding on the right was shown on a brain turned with its left side to the reader."""
    i = PAGE.index("zsel=first?first.id:null")
    assert "openSide=zsel" in PAGE[i:i + 120] and "BRAIN.view(openSide" in PAGE


def test_a_weak_arm_opens_the_movement_zone():
    """The symptom base names the most telling region first; the map takes it, not the first zone of the list."""
    from neurolens.outputs.case_dictionary import load_zones
    from neurolens.outputs.findings_map import build_map
    row = {"symptom": "слабость правой руки", "kb": "motor_deficit", "verdict": "weak", "expected_sides": ["L"], "expected_regions": ["central", "frontal"]}
    r = result(symptoms={"rows": [row], "unexplained": []})
    from neurolens.pipeline.config_loader import load_configs
    zones = build_map(build_case(r, load_dictionary(), load_configs().thresholds), r, None, load_zones())["zones"]
    assert [z["id"] for z in zones if any(e["first"] for e in z["expected"])] == ["central_L"]
    assert "e.first" in PAGE
