"""Synthetic tests of the increment-125 Siena loader and assessment (no real data, no network)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import run_prereg125_siena as r  # noqa: E402

TXT = """PN06

Data Sampling Rate: 512 Hz

Seizure n 1(in sleep):
File name: PNO6-1.edf
Registration start time: 04.21.22
Registration end time: 07.01.37
Seizure start time: 05.54.25
Seizure end time: 05.55.29

Seizure n 2:
File name: PN06-2.edf
Registration start time: 21.11.29
Registration end time: 00.41.49
Seizure start time: 23.39.09
Seizure end time: 23.40.18

Seizure n 3 (x):
File name: PN06-3.edf
Registration start time: 23.50.00
Registration end time: 02.00.00
Seizure start time: 00.10.00
Seizure end time: 01.30.00
"""


def test_parse_and_plan():
    s = r.parse_seizures(TXT)
    assert [x["file"] for x in s] == ["PN06-1.edf", "PN06-2.edf", "PN06-3.edf"]
    assert s[0]["onset_s"] == 5 * 3600 + 54 * 60 + 25 - (4 * 3600 + 21 * 60 + 22) and s[0]["dur_s"] == 64
    assert s[1]["onset_s"] == 2 * 3600 + 27 * 60 + 40            # clock times are plain here
    assert s[2]["onset_s"] == 20 * 60 and s[2]["dur_s"] == 4800      # crosses midnight; too long -> no plan
    assert r.plan(s[0], 9615) == {"I": s[0]["onset_s"], "B": s[0]["onset_s"] - 1200, "C": s[0]["onset_s"] - 1800}
    assert r.plan(s[2], 9000) is None and r.plan({"onset_s": 1000, "dur_s": 60}, 5000) is None and r.plan({"onset_s": 4990, "dur_s": 60}, 5000) is None


def test_channel_names():
    keep, names = r.std_names(["EEG Fp1", "EEG FP2", "EEG Fz", "EEG Fc1", "EKG EKG", "1", "EEG T5"])
    assert names == ["Fp1", "Fp2", "Fz", "T5"] and keep == [0, 1, 2, 6]


def make_rows(shift_l, side, n_pat=12, ctl_shift=0.0):
    rng = np.random.default_rng(3)
    rows = []
    for k in range(n_pat):
        pid = f"PN{k:02d}"
        def cells(sh):
            return [{"region": g, "side": s, "band": b, "d_log10": float(rng.normal(0, 0.03) + (sh if s == "L" else -sh))} for g in r.r123.REG for s in "LR" for b in r.r123.BANDS]
        rows.append({"patient": pid, "lat": side, "pairs": [{"kind": "SZ", "seizure": 0, "cells": cells(shift_l)}, {"kind": "CTL", "seizure": 0, "cells": cells(ctl_shift)}]})
    return rows


def test_assess_confirms_and_rejects():
    ok = r.assess(make_rows(0.6, "L"))
    assert ok["H1"]["ok"] and ok["H2"]["ok"] and ok["H3"]["ok"] and ok["decision"] == "sign_and_flag_confirmed"
    wrong = r.assess(make_rows(-0.6, "L"))       # opposite sign for a left focus
    assert not wrong["H1"]["ok"] and wrong["decision"] != "sign_and_flag_confirmed"
    few = r.assess(make_rows(0.6, "R", n_pat=5))
    assert few["H1"]["evaluable"] is False and few["decision"] == "not_confirmed"


def write_edf(path, labels, fs=64, n_rec=200):
    ns = len(labels)
    f = lambda s, w: str(s).ljust(w)[:w].encode()  # noqa: E731
    h = f("0", 8) + f("x", 80) + f("x", 80) + f("01.01.20", 8) + f("00.00.00", 8) + f(256 + 256 * ns, 8) + f("", 44) + f(n_rec, 8) + f(1, 8) + f(ns, 4)
    h += b"".join(f(l, 16) for l in labels) + f("", 80 * ns) + f("uV", 8 * ns) + f(-3200, 8) * ns + f(3200, 8) * ns + f(-32768, 8) * ns + f(32767, 8) * ns + f("", 80 * ns) + f(fs, 8) * ns + f("", 32 * ns)
    rng = np.random.default_rng(0)
    data = rng.integers(-1000, 1000, size=(n_rec, ns, fs)).astype("<i2")
    Path(path).write_bytes(h + data.tobytes())
    return data


def test_read_blocks_local_edf(tmp_path):
    labels = ["EEG Fp1", "EEG O1", "EEG F3", "EKG EKG", "EEG Cz", "EEG Fc1"]
    p = tmp_path / "a.edf"
    data = write_edf(p, labels)
    url = "file://" + str(p)
    hdr = r.get_header(url)
    assert hdr["n_rec"] == 200 and hdr["ns"] == 6
    out = r.read_blocks(url, hdr, {"B": 10, "I": 100})
    names, x, fs = out["I"]
    assert names == ["Fp1", "O1", "F3", "Cz"] and fs == 64 and x.shape == (4, 60 * 64)
    want = data[100:160, 1, :].reshape(-1).astype(float) * (6400 / 65535)
    assert abs(np.corrcoef(x[1], want)[0, 1]) > 0.999


def test_parse_short_layout():
    t = "PN01\n\nFile name: PN01.edf\nRegistration start time: 19.00.44\nRegistration end time: 08.29.41\n\nSeizure n 1 \nStart time: 21:51:02\nEnd time: 21.51.56\n\nSeizure n 2 \nStart time: 07.53.17\nEnd time: 07.54.31\n"
    s = r.parse_seizures(t)
    assert [(x["file"], x["onset_s"], x["dur_s"]) for x in s] == [("PN01.edf", 2 * 3600 + 50 * 60 + 18, 54), ("PN01.edf", 12 * 3600 + 52 * 60 + 33, 74)]


def test_parse_registration_carried_over():
    t = "PN12\n\nSeizure n 1:\nFile name: PN12-1.2.edf\nRegistration start time: 15.51.31\nSeizure start time: 16:13.23\nSeizure end time: 16.14.26\n\nSeizure n 2:\nFile name: PN12-1.2.edf\nSeizure start time: 18.31.01\nSeizure end time: 18.32.09\n"
    s = r.parse_seizures(t)
    assert len(s) == 2 and s[1]["onset_s"] == 2 * 3600 + 39 * 60 + 30 and s[0]["onset_s"] == 21 * 60 + 52
