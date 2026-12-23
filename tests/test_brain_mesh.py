import base64
import json
from pathlib import Path

import numpy as np
import pytest

from neurolens.layer3_features.regional import REGIONS

OUT = Path(__file__).resolve().parents[1] / "src/neurolens/outputs"


@pytest.fixture(scope="module")
def mesh():
    m = json.loads((OUT / "brain_mesh.json").read_text(encoding="utf-8"))
    get = lambda k, t: np.frombuffer(base64.b64decode(m[k]), t)
    return {**m, "P": get("p", "<i2").reshape(-1, 3) / 20000, "F": get("f", "<u2").reshape(-1, 3), "Z": get("z", "u1"), "C": get("c", "u1")}


def test_size(mesh):
    assert mesh["P"].shape == (20484, 3) and mesh["F"].shape == (40960, 3) and mesh["F"].max() == 20483
    assert len(mesh["Z"]) == len(mesh["C"]) == 20484


def test_every_electrode_is_over_its_own_region(mesh):
    el = {e["name"]: np.array(e["at"]) for e in mesh["electrodes"]}
    assert set(el) == {c for cs in REGIONS.values() for c in cs}
    for r, chans in enumerate(REGIONS.values()):
        for c in chans:
            near = np.argsort(np.linalg.norm(mesh["P"] - el[c], axis=1))[:25]
            assert np.mean(mesh["Z"][near] // 2 == r) > 0.5, c


def test_sides_are_not_mirrored(mesh):
    el = {e["name"]: e["at"] for e in mesh["electrodes"]}
    assert el["F7"][0] > 0 > el["F8"][0] and el["Fz"][2] > el["Pz"][2] and el["Cz"][1] > el["T3"][1]
    inside = mesh["Z"] < 10
    assert (mesh["P"][inside & (mesh["Z"] % 2 == 0), 0] > -0.05).all() and (mesh["P"][inside & (mesh["Z"] % 2 == 1), 0] < 0.05).all()


def test_speech_centres_are_on_the_left_only(mesh):
    ids = mesh["centers"]
    for c in ("broca", "wernicke"):
        assert (mesh["P"][mesh["C"] == ids.index(c) + 1, 0] > 0).all()
    for c in ids:
        sides = {l["side"] for l in mesh["labels"] if l["center"] == c}
        assert sides == ({"L"} if c in ("broca", "wernicke") else {"L", "R"}), c


def test_licences_travel_with_the_data():
    t = (OUT / "BRAIN_LICENSES.txt").read_text(encoding="utf-8")
    assert "FreeSurfer Software License Agreement" in t and "PART B" in t.upper() and t.count("BSD 3-Clause") + t.count("Redistribution and use") >= 2
