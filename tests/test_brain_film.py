"""Increment 210: the film of activity. The calculations of the page are compared with independent ones in numpy and scipy."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt
from scipy.special import eval_legendre

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the calculations of the page")
CH = json.loads((ROOT / "scripts/film_clips.json").read_text())["channels"]


def js(code, data=None, *args):
    p = subprocess.run(["node", "-e", "const F=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(0)),A=process.argv.slice(2);(async()=>{" + code + "})()", str(ROOT / "scripts/film.js"), *map(str, args)],
                       capture_output=True, text=True, input=json.dumps(data))
    assert p.returncode == 0, p.stderr[-900:]
    return json.loads(p.stdout)


def g(cos):
    return sum((2 * n + 1) / (n * (n + 1)) ** 4 * eval_legendre(n, cos) for n in range(1, 8)) / (4 * np.pi)


def test_the_spline_is_the_one_of_perrin():
    rng = np.random.default_rng(1)
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
    e, q = unit(rng.normal(size=(19, 3))), unit(rng.normal(size=(40, 3)))
    v = rng.normal(0, 30, 19)
    W = np.array(js("console.log(JSON.stringify(Array.from(F.splineWeights(d.e,d.q))))", {"e": e.tolist(), "q": q.tolist()})).reshape(40, 19)
    n = 19
    M = np.zeros((n + 1, n + 1))
    M[:n, :n], M[:n, n], M[n, :n] = g(e @ e.T) + 1e-7 * np.eye(n), 1, 1
    s = np.linalg.solve(M, np.r_[v, 0])
    assert np.allclose(W @ v, g(q @ e.T) @ s[:n] + s[n], atol=3e-3 * np.abs(v).max())
    assert np.allclose(W.sum(1), 1, atol=1e-4)                                   # the same voltage everywhere stays the same


def test_a_source_under_one_electrode_is_strongest_there():
    r = js("const e=F.directions(d.m),W=F.splineWeights(e,e);console.log(JSON.stringify(Array.from(W)))", {"m": {"electrodes": json.loads((ROOT / "src/neurolens/outputs/brain_mesh.json").read_text())["electrodes"]}})
    W = np.array(r).reshape(19, 19)
    assert (W.argmax(1) == np.arange(19)).all() and np.diag(W).min() > .95


def test_rhythm_strength_follows_the_band():
    fs, t = 200, np.arange(2000) / 200
    x = np.stack([20 * np.sin(2 * np.pi * 10 * t) * (t > 5), 20 * np.sin(2 * np.pi * 2 * t)])
    a, d = js("console.log(JSON.stringify(['alpha','delta'].map(b=>F.strength(d.x.map(r=>Float32Array.from(r)),200,b).map(r=>Array.from(r)))))", {"x": x.tolist()})
    a, d = np.array(a), np.array(d)
    assert a[0, 1400:1800].mean() == pytest.approx(20 / np.sqrt(2), rel=.1) and a[0, 200:800].max() < 1.5 and a[1, 300:1700].max() < 1.5
    assert d[1, 400:1600].mean() == pytest.approx(20 / np.sqrt(2), rel=.15) and d[0, 1300:1800].max() < 1.5


def test_filter_agrees_with_scipy():
    x = np.random.default_rng(3).normal(0, 20, 4000)
    got = np.array(js("console.log(JSON.stringify(Array.from(F.bandpass(Float64Array.from(d),200,1,35))))", x.tolist()))
    want = sosfiltfilt(butter(2, (1, 35), "bandpass", fs=200, output="sos"), x)
    assert np.corrcoef(got[400:-400], want[400:-400])[0, 1] > .98


def write_edf(path, labels, x, fs=256, **head):
    import pyedflib

    w = pyedflib.EdfWriter(str(path), len(labels), file_type=pyedflib.FILETYPE_EDFPLUS)
    w.setPatientName(head.get("patient", "Ivanov"))
    w.setSignalHeaders([{"label": n, "dimension": head.get("unit", "uV"), "sample_frequency": fs, "physical_min": -800, "physical_max": 800, "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": ""} for n in labels])
    w.writeSamples([r for r in x])
    w.close()


OPEN = "const fs=require('fs'),b=fs.readFileSync(A[0]);let read=0;const file={size:b.length,slice:(a,z)=>({arrayBuffer:async()=>{read+=z-a;const c=b.subarray(a,z);return c.buffer.slice(c.byteOffset,c.byteOffset+c.length)}})};"


def test_a_recording_from_the_computer_is_read_in_pieces(tmp_path):
    fs, n = 256, 256 * 120
    x = np.random.default_rng(5).normal(0, 30, (20, n))
    names = [f"EEG {({'T3': 'T7', 'T6': 'P8'}).get(c, c).upper()}-Ref" for c in CH] + ["ECG"]
    write_edf(tmp_path / "a.edf", names, x)
    r = js(OPEN + "const h=await F.openEdf(file),p=await F.readPiece(file,h,40,10);console.log(JSON.stringify({h:{...h,bytes:0},x:p.x.map(r=>Array.from(r)),read,size:b.length,fs:p.fs}))", None, tmp_path / "a.edf")
    assert r["h"]["found"] == CH and r["h"]["seconds"] == 120 and r["fs"] == 256
    want = x[:19, 40 * fs:50 * fs]
    assert np.allclose(np.array(r["x"]), want, atol=.05)
    assert r["read"] < .35 * r["size"]
    assert "Ivanov" not in json.dumps(r["h"])


def test_bad_files_are_refused_in_plain_words(tmp_path):
    x = np.zeros((19, 256 * 20))
    write_edf(tmp_path / "bip.edf", [f"{a}-{b}" for a, b in zip(CH, CH[1:] + CH[:1])], x)
    write_edf(tmp_path / "few.edf", CH[:8], x[:8])
    (tmp_path / "text.edf").write_bytes(b"hello " * 100)
    say = [js(OPEN + "try{await F.openEdf(file);console.log('\"ok\"')}catch(e){console.log(JSON.stringify(e.message))}", None, tmp_path / f) for f in ("bip.edf", "few.edf", "text.edf")]
    assert "монтаж" in say[0] and "электрод" in say[1] and "EDF" in say[2]


def test_millivolts_are_understood(tmp_path):
    x = np.random.default_rng(5).normal(0, .03, (19, 256 * 20))
    write_edf(tmp_path / "m.edf", CH, x, unit="mV")
    r = js(OPEN + "const h=await F.openEdf(file),p=await F.readPiece(file,h,0,5);console.log(JSON.stringify(Array.from(p.x[0]).slice(0,500)))", None, tmp_path / "m.edf")
    assert np.allclose(r, x[0, :500] * 1000, atol=25)


def test_the_page_is_offline_and_names_its_sources():
    page = (ROOT / "docs/brain_film.html").read_text(encoding="utf-8")
    assert "default-src 'none'" in page and not re.search(r"fetch\(|XMLHttpRequest|WebSocket|sendBeacon|<script src|<link", page)
    for w in ("CC0", "CC BY", "Siena", "vepiset", "NMT", "не точное место", "врач"):
        assert w in page, w


def test_clips_show_what_they_say():
    import base64

    d = json.loads((ROOT / "scripts/film_clips.json").read_text())
    x = {k: np.frombuffer(base64.b64decode(c["uv5"]), "<i2").reshape(19, -1) / 5 for k, c in d["clips"].items()}
    f = np.fft.rfftfreq(x["alpha"].shape[1], 1 / 200)
    p = np.abs(np.fft.rfft(x["alpha"][CH.index("O2")])) ** 2
    w = (f > 2) & (f < 20)
    assert 8 <= f[w][p[w].argmax()] <= 12
    assert all(np.percentile(np.abs(v), 99) < 600 for v in x.values()) and all(np.abs(v.mean(0)).max() < 1 for v in x.values())
    s = x["seizure"]
    assert s[:, 2000:3000].std() > 4 * s[:, 1400:1800].std()
    k = np.abs(x["blink"]).max(1)
    assert {CH[i] for i in np.argsort(k)[-3:]} <= {"Fp1", "Fp2", "F7", "F8", "F3", "F4"}


# ---- increment 211: the whole recording at a glance
def long_edf(path, seconds=600, fs=256):
    rng = np.random.default_rng(11)
    t = np.arange(seconds * fs) / fs
    x = rng.normal(0, 8, (19, len(t)))
    for c in ("T4", "F8", "C4"):
        x[CH.index(c)] += 90 * np.sin(2 * np.pi * 3 * t) * ((t >= 300) & (t < 315))
    x[CH.index("O1")] += 150 * np.sin(2 * np.pi * 2 * t) * ((t >= 450) & (t < 455))
    import pyedflib

    w = pyedflib.EdfWriter(str(path), 19, file_type=pyedflib.FILETYPE_EDFPLUS)
    w.setSignalHeaders([{"label": n, "dimension": "uV", "sample_frequency": fs, "physical_min": -800, "physical_max": 800, "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": ""} for n in CH])
    w.writeSamples([r for r in x])
    w.writeAnnotation(120.5, -1, "глаза закрыты")
    w.writeAnnotation(300, 15, "Приступ")
    w.close()


def test_the_whole_recording_is_measured_second_by_second(tmp_path):
    long_edf(tmp_path / "l.edf")
    r = js(OPEN + "const h=await F.openEdf(file),s=[];for(const c of [7,64]){const o=await F.overview(file,h,()=>{},c);s.push({n:o.n,all:Array.from(o.all.subarray(o.n*11,o.n*12)),marks:o.marks,top:F.peaks(o,h.found)})}console.log(JSON.stringify(s))", None, tmp_path / "l.edf")
    a, b = r
    assert a["n"] == 600 and np.allclose(a["all"], b["all"], rtol=1e-4)                 # the size of the pieces does not matter
    t4 = np.array(a["all"])                                                             # row 11 is T4
    assert t4[303:312].mean() > 5 * np.median(t4) and CH[11] == "T4"
    top = sorted(a["top"], key=lambda p: p["t"])
    assert [300 <= top[0]["t"] <= 312, 449 <= top[1]["t"] <= 455, len(top)] == [True, True, 2]
    assert top[0]["where"] in ("T4", "F8", "C4") and top[0]["few"] is False and top[1]["where"] == "O1" and top[1]["few"] is True
    assert 12 <= top[0]["lasts"] <= 18 and top[0]["times"] > 4
    assert [(round(m["t"], 1), m["text"]) for m in a["marks"]] == [(120.5, "глаза закрыты"), (300.0, "Приступ")]


def test_an_even_recording_has_no_strong_places(tmp_path):
    write_edf(tmp_path / "q.edf", CH, np.random.default_rng(2).normal(0, 20, (19, 256 * 300)))
    r = js(OPEN + "const h=await F.openEdf(file),o=await F.overview(file,h,()=>{});console.log(JSON.stringify(F.peaks(o,h.found)))", None, tmp_path / "q.edf")
    assert r == []


def test_table_of_the_piece():
    fs, t = 200, np.arange(4000) / 200
    x = np.random.default_rng(4).normal(0, .5, (19, 4000))
    x[CH.index("O1")] += 20 * np.sin(2 * np.pi * 10 * t)
    x[CH.index("O2")] += 8 * np.sin(2 * np.pi * 10 * t)
    r = js("const x=d.x.map(r=>Float32Array.from(r)),b={};for(const k in F.FBAND)b[k]=F.strength(x,200,k);console.log(JSON.stringify({t:F.table(b,d.ch),p:F.backRhythm(x,200,d.ch)}))", {"x": x.tolist(), "ch": CH})
    row = next(q for q in r["t"] if q["area"] == "затылок")
    assert row["L"]["alpha"] == pytest.approx(20 / np.sqrt(2), rel=.1) and row["R"]["alpha"] == pytest.approx(8 / np.sqrt(2), rel=.1)
    assert row["differ"] == ["alpha"] and not any(q["differ"] for q in r["t"] if q["area"] != "затылок")
    assert r["p"] == pytest.approx(10, abs=.3)
    assert js("console.log(JSON.stringify(F.backRhythm(d.x.map(r=>Float32Array.from(r)),200,d.ch)))", {"x": np.random.default_rng(6).normal(0, 10, (19, 4000)).tolist(), "ch": CH}) is None


def test_blinking_is_not_called_the_main_rhythm():
    import base64

    d = json.loads((ROOT / "scripts/film_clips.json").read_text())
    got = {}
    for k, c in d["clips"].items():
        x = np.frombuffer(base64.b64decode(c["uv5"]), "<i2").reshape(19, -1) / 5
        got[k] = js("console.log(JSON.stringify(F.backRhythm(d.x.map(r=>Float32Array.from(r)),200,d.ch)))", {"x": x.tolist(), "ch": CH})
    assert got["blink"] is None and got["seizure"] is None and 8 <= got["alpha"] <= 12 and 8 <= got["spike"] <= 12
