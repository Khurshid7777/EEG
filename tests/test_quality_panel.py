"""Synthetic tests of the input-quality panel."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import quality_panel as q  # noqa: E402


def res(dur=600, nreg=19, af=0.1, sqi=0.99, amp=20.0, fs=250, suspect=False):
    return {"recording": {"duration_s": dur, "sampling_rate_hz": fs, "channel_names": ["a"] * nreg, "quality": {"per_channel_sqi": [sqi, 1.0]}},
            "regional": {"n_electrodes": nreg, "artefact_window_fraction": af}, "record_summary": {"robust_amplitude_uv": amp}, "montage_check": {"suspect": suspect}}


def test_row_flags():
    assert q.row("a", res())["status"] == "ok"
    r = q.row("b", res(dur=60, af=0.7, sqi=0.2, fs=128))
    assert set(r["flags"]) == {"short", "artefact_heavy", "poor_contact", "low_fs"} and r["status"] == "warn"
    assert q.row("c", res(nreg=5))["status"] == "bad" and q.row("d", res(suspect=True))["status"] == "bad"
    assert q.row("e", {})["status"] == "ok"      # missing fields are not flagged


def test_drift_and_render(tmp_path):
    rs = {f"r{i:03d}": res(af=0.10 + 0.01 * (i % 3), amp=20 + (i % 3)) for i in range(60)}
    for i in range(50, 60):
        rs[f"r{i:03d}"] = res(af=0.45, amp=20 + (i % 3))
    rs["broken"] = None
    o = q.build(rs, last=10)
    assert o["n"] == 60 and o["unreadable"] == ["broken"]
    assert o["drift"]["artefact_fraction"]["flag"] is True and o["drift"]["amp_uv"]["flag"] is False
    assert q.build({"a": res()}, 5)["drift"]["amp_uv"]["evaluable"] is False
    html = q.render(o)
    assert "Панель качества" in html and "<b>флаг</b>" in html
    d = tmp_path / "res"
    d.mkdir()
    for k, v in rs.items():
        (d / f"{k}.json").write_text(json.dumps(v))
    q.main(["x", str(d), str(tmp_path / "p.html"), "--json", str(tmp_path / "p.json"), "--last", "10"])
    assert (tmp_path / "p.html").exists()
