"""Increment 181: the list of what happens where."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nerve_atlas as atlas  # noqa: E402
import nerve_exam as exam  # noqa: E402
from nerve_conditions import CONDITIONS  # noqa: E402


def test_every_condition_is_complete_and_points_to_a_known_place():
    js = (ROOT / "scripts/nerve_exam.js").read_text(encoding="utf-8")
    known = set(atlas.COURSE) | set(exam.ROOT_NAMES) | {"brain_hand", "brain_leg", "brain_face"} | set(re.findall(r"(?:half|both)\('(\w+)'", js))
    assert len({c[0] for c in CONDITIONS}) == len(CONDITIONS) >= 50
    for name, places, onset, typical, proof, eeg, urgent in CONDITIONS:
        assert places and set(places) <= known, (name, set(places) - known)
        assert onset and typical and proof and eeg and isinstance(urgent, bool), name


def test_no_treatment_is_advised():
    text = " ".join(" ".join(map(str, c)) for c in CONDITIONS).lower()
    assert not re.search(r"\b(мг|доза|принимать|назнач|тромболиз|преднизолон)", text)
