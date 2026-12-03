"""Synthetic tests of the increment-112 assessment (no real data)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg112_retest as r  # noqa: E402
from test_prereg111_assess import cells  # noqa: E402


def make(noise, shift, n=20, seed=3, with_902=True):
    rng = np.random.default_rng(seed); a = []; b = []
    for s in range(1, n + 1):
        for variant in ("full", "s60"):
            for k in range(3):
                a.append({"sub": f"sub-{s:02d}", "kind": "N_EC", "variant": variant, "i": 1, "j": 2, "cells": cells(rng, 0.0, noise)})
                a.append({"sub": f"sub-{s:02d}", "kind": "C", "variant": variant, "i": 1, "j": 1, "cells": cells(rng, shift, noise)})
            if with_902:
                b.append({"sub": f"sub-{s:02d}", "kind": "C", "variant": variant, "cells": cells(rng, shift, noise)})
                b.append({"sub": f"sub-{s:02d}", "kind": "C_SD", "variant": variant, "cells": cells(rng, shift, noise)})
    return a, b


def test_reinstated_only_when_both_parts_pass():
    a, b = make(0.01, -0.3)
    assert r.assess(a, b)["decision"] == "reinstate_marker_for_long_records"
    a, b = make(0.01, -0.3)
    for row in b:                                   # part B shows no eyes effect -> not reinstated
        row["cells"] = cells(np.random.default_rng(0), 0.0, 0.01)
    assert r.assess(a, b)["decision"] != "reinstate_marker_for_long_records"


def test_corridor_or_withdrawn_when_null_noisy():
    a, b = make(0.12, -0.5)
    res = r.assess(a, b)
    assert res["decision"] in ("q95_corridor", "marker_stays_withdrawn") and not res["A_full"]["primary"]["H1"]["ok"]
