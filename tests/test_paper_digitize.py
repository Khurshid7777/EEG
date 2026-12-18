"""Image digitisation (increment 135): small synthetic pages, round trip, CLI, EDF flag."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg135_digitize as r  # noqa: E402
from neurolens import cli  # noqa: E402
from neurolens.layer1_ingest import paper_digitize as pdz  # noqa: E402


def _page(n_ch=3, seed=0):
    fs = 250.0
    t = np.arange(int(10 * fs)) / fs
    rng = np.random.default_rng(seed)
    sig = np.vstack([30 * np.sin(2 * np.pi * (6 + 2 * i) * t) + 8 * rng.standard_normal(t.size) for i in range(n_ch)])
    f = r.display_filter(sig, fs)
    im, ref = r.render_page(f, fs)
    return im, ref


def test_round_trip_clean_and_rotated():
    im, ref = _page()
    for img, lim in ((im, 0.97), (r.degrade(im, 3)[0], 0.9)):
        d = pdz.digitize_array(np.asarray(img, dtype=float), 3, r.SPEED, r.SENS, r.PXMM, ["a", "b", "c"])
        assert d.fs == r.FS_PX and d.data_uv.shape == ref.shape
        rs = [r.trace_metrics(d.data_uv[i], ref[i], r.FS_PX)[0] for i in range(3)]
        assert min(rs) > lim, rs
    assert any("только для просмотра" in w for w in d.warnings)


def test_px_per_mm_from_grid():
    im, _ = _page()
    est = pdz.estimate_px_per_mm(np.asarray(im, dtype=float))
    assert est is not None and abs(est / r.PXMM - 1) < 0.02


def test_cli_digitize_writes_flagged_edf(tmp_path, capsys):
    import pyedflib

    im, _ = _page()
    p = tmp_path / "page.png"
    im.save(p)
    out = tmp_path / "o.edf"
    assert cli.main(["digitize", str(p), "--channels", "Fp1,Fp2,F3", "--px-per-mm", "6", "--out", str(out)]) == 0
    assert "только для просмотра" in capsys.readouterr().out
    f = pyedflib.EdfReader(str(out))
    assert f.getSignalLabels() == ["Fp1", "Fp2", "F3"] and "digitized" in f.getEquipment().lower()
    f.close()


def test_digitized_edf_mode_a_with_warning_and_quantitative_views_blocked(tmp_path):
    import pytest

    from neurolens.contracts.report import OperatingMode
    from neurolens.layer1_ingest.base import DigitizedInputError
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.pipeline.pipeline import Pipeline

    im, _ = _page()
    d = pdz.digitize_array(np.asarray(im, dtype=float), 3, r.SPEED, r.SENS, r.PXMM, ["Fp1", "Fp2", "F3"])
    edf = pdz.save_edf(d, tmp_path / "dig.edf")
    assert ingest(edf).provenance.digitized is True
    pipe = Pipeline(provider_pref="deterministic")
    out = pipe.analyze_file(edf, mode=OperatingMode.A_DECISION_SUPPORT)             # D175: mode A allowed ...
    assert "digitized_from_image" in str(out.result_json)                           # ... with a visible flag
    outb = pipe.analyze_file(edf, mode=OperatingMode.B_AUTONOMOUS)                  # ... mode B closed (D65)
    assert outb.gate.passed is False
    with pytest.raises(DigitizedInputError):                                        # quantitative regional views stay blocked
        cli.main(["regional", str(edf), "--html", str(tmp_path / "x.html")])
    with pytest.raises(DigitizedInputError):
        cli.main(["regional-compare", str(edf), str(edf), "--html", str(tmp_path / "y.html")])


def test_ordinary_edf_is_not_flagged(demo_edf):
    from neurolens.layer1_ingest.registry import ingest

    assert ingest(demo_edf).provenance.digitized is False
