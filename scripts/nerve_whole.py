"""One page for one person: examination, EEG, nerves and muscles, hearing and evoked potentials side by side (increment 207).

Invented people. No diagnosis and no treatment advice: what agrees, what contradicts, what is missing, what cannot wait."""
from __future__ import annotations

import nerve_auto as auto
import nerve_ear as ear
import nerve_enmg as enmg

TESTS = {"exam": "Осмотр", "eeg": "ЭЭГ", "nerves": "Проведение по нервам", "needle": "Игольчатая ЭМГ", "rns": "Частая стимуляция", "ear": "Слуховые потенциалы", "ep": "Вызванные потенциалы", "veg": "Пульс, давление, пот"}
# what a normal result says about a place: 2 - speaks against it, 1 - does not exclude it, 0 - does not look there at all
SEES = {"eeg": {"brain": 1}, "veg": {"poly": 1, "auto": 1}, "nerves": {"auto": 1, "nerve": 2, "poly": 2, "plexus": 1, "root": 1, "cauda": 1, "neuron": 1, "muscle": 1},
        "needle": {"root": 1, "muscle": 1, "neuron": 2, "plexus": 2, "nerve": 1, "poly": 1, "cauda": 1}, "rns": {"junction": 1}, "ear": {"stem": 1, "ear": 2}, "ep": {"cord": 1, "eye": 2, "stem": 1, "brain": 1}}
# what would check the place next; pictures of the brain and cord are named because these tests do not replace them
NEXT = {"brain": ["снимок мозга (КТ или МРТ)", "eeg"], "stem": ["снимок мозга, лучше МРТ", "ear"], "third": ["снимок мозга с сосудами"], "cord": ["МРТ спинного мозга", "ep"], "root": ["needle", "nerves"], "plexus": ["needle", "nerves", "снимок груди и МРТ сплетения"], "nerve": ["nerves", "needle"], "poly": ["nerves", "veg"], "auto": ["сахар крови и список лекарств", "nerves"], "flow": ["анализ крови, список лекарств, ЭКГ"], "cauda": ["МРТ всего позвоночника", "needle"],
        "neuron": ["МРТ шеи, чтобы исключить сдавление", "needle", "nerves"], "muscle": ["needle"], "junction": ["rns"], "ear": ["проверка слуха"], "eye": ["осмотр глаз"]}
EEG = {"kind": [["", "не делали"], ["ok", "норма"], ["slow", "замедление в одном месте"], ["spike", "разряды в одном месте"], ["seizure", "приступ во время записи"], ["diffuse", "замедление по всей голове"]],
       "area": [["central", "центральная область"], ["frontal", "лоб"], ["temporal", "висок"], ["parietal", "темя"], ["occipital", "затылок"]], "side": [["L", "слева"], ["R", "справа"]]}
# places of the examination that lie under this part of the head
UNDER = {"central": ["brain_hand", "brain_leg", "brain_face", "hemisphere"], "frontal": ["brain_face", "brain_hand", "brain_leg", "hemisphere"], "temporal": ["brain_face", "hemisphere"], "parietal": ["brain_space", "brain_hand"], "occipital": ["brain_vision"]}

_P = {k: p["v"] for k, p in enmg.presets().items()}
_A = {k: p["v"] for k, p in ear.presets().items()}
_V = {k: p["v"] for k, p in auto.presets().items()}
_bad = lambda *k: {x: "bad" for x in k}  # noqa: E731
_ok = lambda *k: {x: "ok" for x in k}  # noqa: E731


def people() -> dict:
    """main: the first place the page must name; by: the investigations that point there."""
    return {
        "wrist": {"name": "Женщина 45 лет, по ночам немеют пальцы", "marks": {**_bad("s_index|R", "s_middle|R", "tinel_wrist|R", "thumb_abd|R"), **_ok("s_little|R", "fing_abd|R", "r_biceps|R", "s_outer_arm|R")}, "enmg": _P["wrist"],
                  "main": "median|R", "by": ["exam", "nerves"]},
        "root": {"name": "Мужчина 45 лет, болит поясница, свисает стопа", "marks": {**_bad("foot_up|R", "toe_up|R", "foot_in|R", "hip_abd|R", "s_foot_top|R", "slr|R"), **_ok("r_ankle|R", "foot_down|R", "babinski|R", "r_knee|R")}, "enmg": _P["root"],
                 "main": "L5|R", "by": ["exam", "needle"]},
        "stroke": {"name": "За минуты ослабла правая рука и перекосило рот", "marks": {**_bad("sudden|M", "smile|R", "fing_ext|R", "fing_abd|R", "wrist_ext|R", "speech|M"), "r_biceps|R": "high", **_ok("brow|R")}, "eeg": {"kind": "slow", "area": "central", "side": "L"},
                   "main": "brain_hand|L", "by": ["exam", "eeg"], "urgent": True},
        "foot": {"name": "Свисает стопа, но дело не в нерве", "marks": {**_bad("foot_up|R", "toe_up|R", "babinski|R", "tone|R"), "r_ankle|R": "high", "r_knee|R": "high", **_ok("s_foot_top|R", "slr|R", "fing_ext|R", "smile|R", "pain_leg|L", "vibration|R")}, "enmg": dict(enmg.HEALTHY),
                 "eeg": {"kind": "slow", "area": "central", "side": "L"}, "main": "brain_leg|L", "by": ["exam", "eeg"]},
        "acute": {"name": "Две недели слабеют ноги, потом руки", "marks": {**_bad(*[f"{k}|{s}" for k in ("foot_up", "foot_down", "knee_ext", "fing_ext", "fing_abd") for s in "LR"], "rising|M"), **{f"{k}|{s}": "low" for k in ("r_knee", "r_ankle", "r_biceps") for s in "LR"}, **_ok("level|M", "babinski|L", "babinski|R")},
                  "enmg": _P["sheath"], "main": "acute", "by": ["exam", "nerves"], "urgent": True},
        "stem": {"name": "Двоится и шатает, слышит хорошо", "marks": {**_bad("diplopia|M", "ataxia_arm|L", "horner|L", "pain_arm|R", "pain_leg|R")}, "ear": _A["upper"], "eeg": {"kind": "ok"}, "main": "brainstem|L", "by": ["exam", "ear"], "urgent": True},
        "two": {"name": "Немеют пальцы, и стали неловкими ноги", "marks": {**_bad("babinski|L", "babinski|R", "clonus|L", "clonus|R", "tone|L", "tone|R", "closed|M", "vibration|L", "vibration|R"), "r_knee|L": "high", "r_knee|R": "high"}, "enmg": _P["wrist"],
                "main": "cord", "by": ["exam"], "also": "median|R", "apart": True, "urgent": True},
        "junction": {"name": "К вечеру двоится и опускаются веки", "marks": _bad("ptosis|L", "ptosis|R", "diplopia|M", "fatigue|M", "sh_abd|L", "sh_abd|R"), "enmg": _P["junction"], "main": "junction", "by": ["exam", "rns"]},
        "epilepsy": {"name": "Замирает на минуту, в осмотре всё в норме", "marks": {"seizure|M": "bad", **_ok("smile|L", "smile|R", "fing_ext|L", "fing_ext|R", "speech|M")}, "eeg": {"kind": "spike", "area": "temporal", "side": "L"}, "main": "eeg:temporal|L", "by": ["eeg"], "urgent": True},
        "against": {"name": "Немеет мизинец, но измерили не то", "marks": {**_bad("s_little|L", "fing_abd|L", "tinel_elbow|L"), **_ok("s_index|L", "s_inner_arm|L")}, "enmg": dict(enmg.HEALTHY), "main": "ulnar|L", "by": ["exam"], "against": ["nerves"]},
        "feet": {"name": "Полгода горят стопы, все исследования в норме", "marks": _ok("r_ankle|L", "r_ankle|R", "s_sole|L", "s_sole|R", "babinski|L", "babinski|R", "foot_up|L", "foot_up|R"), "enmg": dict(enmg.HEALTHY), "eeg": {"kind": "ok"}, "main": None, "by": []},
        "small": {"name": "Горят и немеют стопы, рефлексы и ЭНМГ в норме", "marks": {**_bad("s_sole|L", "s_sole|R"), **_ok("r_ankle|L", "r_ankle|R", "vibration|L", "vibration|R", "foot_up|L", "foot_up|R", "babinski|L", "babinski|R")}, "enmg": dict(enmg.HEALTHY), "veg": _V["sweat"], "main": "small", "by": ["exam", "veg"]},
    }


def data() -> dict:
    return {"tests": TESTS, "sees": SEES, "next": NEXT, "eeg": EEG, "under": UNDER, "people": people()}
