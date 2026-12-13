"""Synthetic tests of the increment-120 stream reader, block selection and assessment (no real data, no network)."""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg120_anphy_sleep as r  # noqa: E402
from test_prereg114_assess import gen  # noqa: E402


def make_edf(n_rec=200, fs=20):
    labels = ["Fp1", "Cz", "SO1", "EDF Annotations"]
    ns = len(labels)
    nsamp = [fs, fs, fs, 30]
    pad = lambda s, w: s.ljust(w)[:w].encode()  # noqa: E731
    h = pad("0", 8) + pad("X", 80) + pad("Startdate", 80) + pad("20.12.2315.40.20", 16) + pad(str(256 + 256 * ns), 8) + pad("EDF+D", 44) \
        + pad(str(n_rec), 8) + pad("1", 8) + pad(str(ns), 4)
    H = b"".join(pad(l, 16) for l in labels) + b"".join(pad("", 80) for _ in labels) + b"".join(pad("uV", 8) for _ in labels) \
        + b"".join(pad("-8000", 8) for _ in labels) + b"".join(pad("8000", 8) for _ in labels) + b"".join(pad("-32768", 8) for _ in labels) \
        + b"".join(pad("32767", 8) for _ in labels) + b"".join(pad("", 80) for _ in labels) + b"".join(pad(str(n), 8) for n in nsamp) \
        + b"".join(pad("", 32) for _ in labels)
    body = bytearray()
    for k in range(n_rec):
        for i in range(3):
            body += (np.full(fs, 100 * (i + 1) + k, dtype="<i2")).tobytes()
        tal = f"+{k}\x14\x14\x00".encode().ljust(60, b"\x00")
        body += tal
    return h + H + bytes(body)


def make_zip(path, edf, scoring):
    def local(name, data, meth):
        c = zlib.compressobj(6, zlib.DEFLATED, -15)
        comp = c.compress(data) + c.flush() if meth == 8 else data
        nb = name.encode()
        return struct.pack("<IHHHHHIIIHH", 0x04034b50, 20, 0, meth, 0, 0, zlib.crc32(data), len(comp), len(data), len(nb), 0) + nb + comp, len(comp)
    out, cd, off = bytearray(), bytearray(), 0
    for name, data, meth in (("S/s.edf", edf, 8), ("S/test1.txt", scoring, 8)):
        blob, csz = local(name, data, meth)
        nb = name.encode()
        cd += struct.pack("<IHHHHHHIIIHHHHHII", 0x02014b50, 20, 20, 0, meth, 0, 0, zlib.crc32(data), csz, len(data), len(nb), 0, 0, 0, 0, 0, off) + nb
        out += blob
        off += len(blob)
    eocd = struct.pack("<IHHHHIIH", 0x06054b50, 0, 0, 2, 2, len(cd), off, 0)
    Path(path).write_bytes(bytes(out) + bytes(cd) + eocd)


def test_scoring_and_block_selection():
    lines = ["W\t0\t120", "N1\t120\t60", "W\t180\t30", "N2\t210\t120", "N3\t330\t90", "N2\t420\t30", "N2\t1020\t90", "N2\t1500\t120", "R\t1620\t60", "L\t5\t5"]
    ep = r.parse_scoring("\n".join(lines))
    assert ep[0] == "W" and ep[150] == "N1" and ep[330] == "N3" and 5 not in ep
    assert r.blocks_of(ep, "W", 60) == [60]
    p = r.pick_blocks(ep)
    assert p["W"] == 60 and p["N2a"] == 210 and p["N3"] == 330 and p["N2b"] == 1020
    assert r.pick_blocks({0: "W", 30: "N1", 60: "N2"}).get("why")
    ep2 = r.parse_scoring("\n".join(["W\t0\t60", "N2\t60\t60", "W\t120\t60", "N2\t180\t60"]))
    assert r.pick_blocks(ep2)["W"] is not None and r.pick_blocks(ep2)["N3"] is None


def test_zip_read_and_stream(tmp_path):
    edf = make_edf()
    sc = b"W\t0\t60\nN2\t60\t60\n"
    z = tmp_path / "s.zip"
    make_zip(z, edf, sc)
    url = f"file://{z}"
    ents = r.zip_entries(url)
    assert [e["name"] for e in ents] == ["S/s.edf", "S/test1.txt"]
    assert r.read_small(url, ents[1]).startswith("W\t0")
    hdr, got = r.stream_records(url, ents[0], [3, 4, 5, 120])
    assert sorted(got) == [3, 4, 5, 120] and hdr["n_rec"] == 200 and hdr["labels"][0] == "Fp1"
    names, x, fs, ok = r.decode_block(hdr, got, [3, 4, 5])
    assert names == ["Fp1", "Cz"] and fs == 20 and x.shape == (2, 60) and ok
    assert abs(x[0, 0] - (103 * 16000 / 65535 + (-8000 + 32768 * 16000 / 65535))) < 1e-6   # physical scaling
    got2 = dict(got)
    got2[4] = got[5]                                                                      # wrong record in the slot -> time stamps mismatch
    assert r.decode_block(hdr, got2, [3, 4, 5])[3] is False


def test_assessment_synthetic():
    def rows(shift, n=15):
        rng = np.random.default_rng(5)
        out = []
        for p in range(1, n + 1):
            cells = [{"region": k[0], "side": k[1], "band": k[2], "d_log10": float(rng.normal(0, 0.05) + shift)} for k in r.DELTA]
            out.append({"sub": p, "kind": "X", "variant": "s60", "cells": cells})
        return out
    allrows = [{"sub": p, "pairs": [{**a, "kind": "W_N3"} for a in rows(0.9) if a["sub"] == p] + [{**a, "kind": "W_N2"} for a in rows(0.6) if a["sub"] == p]
                + [{**a, "kind": "N2_N2"} for a in rows(0.0) if a["sub"] == p]} for p in range(1, 16)]
    res = r.assess(allrows)
    assert res["A1"]["ok"] and res["A2"]["ok"] and res["A3"]["ok"] and res["decision"] == "sensitivity_and_stability_confirmed"
    few = r.assess(allrows[:5])
    assert few["A1"]["evaluable"] is False and few["decision"] == "not_confirmed"
    assert gen is not None


def test_standard_electrodes_recognised_after_name_fix():
    from neurolens.layer3_features.regional import usable_channels
    lab = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ CZ PZ SO1 SO2 F9 TP9 CP5".split()
    names = [r.MIDLINE.get(n, n) for n in lab if not r.EXCLUDE.match(n)]
    assert len(usable_channels(np.random.randn(len(names), 100), names)) == 19


def test_ref_suffix_names_are_normalised():
    import numpy as np
    names = [n + "-Ref" for n in "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 FZ CZ PZ".split()]
    ser, info = r.series_block(names, np.random.randn(19, 60000) * 10, 1000.0)
    assert info["eligible"] and info["n_std"] == 19
