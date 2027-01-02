"""Increment 235: on the EEG case page the trouble with the recording is named before any calm word."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hunt_false_calm_case as h  # noqa: E402
from test_case_model import result  # noqa: E402

from neurolens.outputs.case_dictionary import load_dictionary  # noqa: E402
from neurolens.outputs.case_model import TEXT, build_case  # noqa: E402

NODE = subprocess.run(["node", "-e", "require('fs').accessSync(require('playwright').chromium.executablePath())"], capture_output=True).returncode == 0 if __import__("shutil").which("node") else False


def test_a_search_that_did_not_run_found_nothing_is_not_said(configs):
    c = lambda **k: build_case({**result(flags=k.get("flags", ()), duration=k.get("duration", 1200.0)), "electrodes": {"silent": k.get("silent", []), "unreliable": 0}, "regional": {"artefact_window_fraction": k.get("art", 0)}}, load_dictionary(), configs.thresholds)["nothing_urgent"]  # noqa: E731
    assert c() is TEXT["nothing_urgent"]
    assert c(flags=["insufficient_eeg_channels:2<4"]) is TEXT["not_searched"] and "не искала" in TEXT["not_searched"]["ru"]
    for k in ({"flags": ["amplitude_implausible:0.1uV"]}, {"duration": 120.0}, {"flags": ["band_cut:beta_cut"]}, {"silent": h.LEFT[:4]}, {"art": .8}):
        assert c(**k) is TEXT["nothing_urgent_weak"], k
    assert c(silent=h.LEFT[:1]) is TEXT["nothing_urgent"]
    assert all(TEXT[k][g] for k in ("not_searched", "nothing_urgent_weak") for g in ("ru", "uz", "en"))


def test_the_order_of_the_page():
    page = (ROOT / "src/neurolens/outputs/case_page.html").read_text(encoding="utf-8")
    place = [page.index(x) for x in ("d.id='critical'", "id='focal-note'", "d.id='electrodes-first'", "d.id='review'", "d.id='warnings'", "id='nothing-urgent'", "el('div',L.main,'k')")]
    assert place == sorted(place)


@pytest.mark.skipif(not NODE, reason="a browser for node is needed")
def test_no_calm_word_before_the_trouble_is_named():
    cs = list(h.cases())
    assert len(cs) > 500
    cs = cs[::5]
    bad = [(c["code"], c["spoil"], b) for c, t in zip(cs, h.texts(cs)) for b in h.false_calm(c, t)]
    assert not bad, (len(bad), bad[:6])
