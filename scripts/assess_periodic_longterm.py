"""Increment 157: the detector of repeating shapes (increment 156) on long-term recordings.

    PYTHONPATH=src:scripts python scripts/assess_periodic_longterm.py marks siena|aubmc DIR [--root EDF_DIR]            # resumable
    PYTHONPATH=src:scripts python scripts/assess_periodic_longterm.py imitation siena|aubmc DIR LIB.npz [--root EDF_DIR] # after marks
    PYTHONPATH=src:scripts python scripts/assess_periodic_longterm.py summary DIR OUT.json [--root SIENA_DIR] [--aubmc DIR]

A long recording is cut into pieces of 20 min with 1 min in common, about the length the detector was trained on; each piece is
filtered and referenced as in the pipeline, the heartbeat comes from the ECG channel or from the piece itself. Saved: every
chain with its features and score, and the events of the first detector in the same piece. ``imitation``: 4 pieces of every
patient without a seizure nearby, 2 variants, 5 trains in a variant (scripts/periodic_imitations.py).
"""
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

from assess_periodic_shape import KINDS, VISIBLE, first_detector, setup, share, slim  # noqa: E402

SEED, N_PIECES, N_VARIANTS = 157, 4, 2
BEFORE_S, AFTER_S = 60.0, 600.0                 # marks from 1 min before to 10 min after a seizure are counted apart
PAD_S = 10.0
AGES = {"PN00": 55, "PN01": 46, "PN03": 54, "PN05": 51, "PN06": 36, "PN07": 20, "PN09": 27, "PN10": 25, "PN11": 58, "PN12": 71,
        "PN13": 34, "PN14": 49, "PN16": 41, "PN17": 42,                                     # subject_info.csv of the Siena database
        "p10": 5, "p11": 4.5, "p12": 8, "p13": 9, "p14": 7, "p15": 8}


def piece(path, t0, t1):
    """UnifiedSignal of the EEG and ECG channels between two times, without reading the rest of the file."""
    import pyedflib

    from neurolens.contracts.signal import PatientInfo, UnifiedSignal
    from neurolens.layer1_ingest.bipolar import is_bipolar_recording
    from neurolens.layer1_ingest.edf import _from_bipolar, _to_microvolts
    from neurolens.layer1_ingest.electrodes import cz_is_reference, detect_electrode_system, is_eeg_channel, normalize_channel_name

    r = pyedflib.EdfReader(str(path))
    try:
        raw = r.getSignalLabels()
        strip = cz_is_reference(raw)
        fs = max(r.getSampleFrequency(i) for i in range(r.signals_in_file))
        if is_bipolar_recording(raw):
            keep = [i for i in range(len(raw)) if r.getSampleFrequency(i) == fs]
            names = raw
        else:
            names = [normalize_channel_name(c, strip_cz=strip) for c in raw]
            keep = [i for i, c in enumerate(names) if r.getSampleFrequency(i) == fs and (is_eeg_channel(c) or c.upper() in ("ECG", "EKG"))]
        a, n = int(round(t0 * fs)), int(round((t1 - t0) * fs))
        x = np.stack([_to_microvolts(r.readSignal(i, a, n), r.getPhysicalDimension(i)) for i in keep]).astype(np.float32)
        names = [names[i] for i in keep]
        if is_bipolar_recording(raw):
            x, names, _ = _from_bipolar(x, names)
    finally:
        r.close()
    return UnifiedSignal(signal=x, sampling_rate_hz=float(fs), channel_names=list(names), electrode_system=detect_electrode_system(list(names)),
                         patient=PatientInfo(age_years=AGES.get(path.parent.name) or AGES[path.name[:3]]))


def prepared(path, t0, t1, duration):
    """(average-reference signal of the piece, QRS times or None): filtered with a margin, which is then cut off."""
    from neurolens.layer2_preprocess.artifacts import flag_artifacts
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.pipeline.pipeline import rereference

    cfg, _ = setup()
    a, b = max(0.0, t0 - PAD_S), min(duration, t1 + PAD_S)
    f = apply_filters(piece(path, a, b), cfg.filters)
    fs = f.sampling_rate_hz
    f = f.with_signal(f.signal[:, int((t0 - a) * fs):int((t1 - a) * fs)])
    art = flag_artifacts(f, mains_hz=cfg.filters.notch_hz)
    return rereference(f, scheme="average"), (art.ecg_qrs_times_s if art.ecg_present else None)


def marks(item):
    from neurolens.layer4_detect import periodic_discharges as shapes
    from neurolens.layer4_detect.periodic import PeriodicPatternDetector

    path, t0, t1, duration = item
    base = {"file": path.name, "patient": path.parent.name if path.parent.name in AGES else path.name[:3], "t0": t0, "t1": t1}
    try:
        cfg, model = setup()
        sig, qrs = prepared(path, t0, t1, duration)
        x = shapes.prepare(sig)
        if x is None:
            return {**base, "missing": sorted(set(shapes.CHANNELS) - {c.upper() for c in sig.channel_names})}
        found = shapes.piece_chains(x, shapes.heart_band(sig.patient.age_years), qrs)
        score = model.decision(np.array([c["x"] for c in found])) if found else []

        class NoFeatures:
            channel_summary = {}

        old = PeriodicPatternDetector()._periodic_discharges(sig, NoFeatures, cfg.thresholds, None)
        amp = float(np.median(np.median(np.abs(x - np.median(x, 1, keepdims=True)), 1)) / .6745)
        return {**base, "ecg": qrs is not None and len(qrs) or 0, "level": amp,
                "chains": [{**{k: c[k] for k in ("n", "hz", "cv", "width_ms", "amplitude", "channel", "field", "x")},
                            "t0": c["t0"] + t0, "t1": c["t1"] + t0, "score": float(s)} for c, s in zip(found, score) if s > 1.0],
                "old": [{"code": e.code, "t0": e.t_start + t0, "t1": e.t_end + t0, "hz": e.acns.frequency_hz, "iic": bool(e.acns.iic),
                         "conf": e.confidence, "run": e.metadata.get("longest_run_s"), "width": e.metadata.get("discharge_width_ms"),
                         "artifact": e.metadata.get("artifact_hypothesis")} for e in old]}
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return {**base, "error": f"{type(exc).__name__}: {exc}"}


def imitation(item):
    from fractions import Fraction

    from neurolens.layer4_detect import periodic_discharges as shapes
    from periodic_imitations import insert, overlaps
    from scipy.signal import resample_poly

    path, t0, t1, duration, patient, variant, lib = item
    base = {"file": path.name, "bg": patient, "piece": t0, "variant": variant}
    try:
        cfg, model = setup()
        sig, qrs = prepared(path, t0, t1, duration)
        x = shapes.prepare(sig)
        with np.load(lib) as z:
            y, trains, alone = insert(x, np.random.default_rng([SEED, zlib.crc32(path.name.encode()), int(t0), variant]), {k: z[k] for k in z.files}, KINDS)
        up = [c.upper() for c in sig.channel_names]
        rows = [up.index(c) for c in shapes.CHANNELS]
        s128 = sig.model_copy(update={"signal": y.astype(np.float32), "channel_names": [sig.channel_names[r] for r in rows], "sampling_rate_hz": shapes.FS})
        ev, out = [slim(e) for e in shapes.detect(s128, model, cfg.thresholds, qrs, long=True)], []
        q = Fraction(int(round(sig.sampling_rate_hz)), int(shapes.FS))
        for t, one in zip(trains, alone):
            add = resample_poly(one, q.numerator, q.denominator, axis=1)[:, :sig.signal.shape[1]]
            full = sig.signal.astype(np.float64).copy()
            full[rows, :add.shape[1]] += add
            old = first_detector(sig, full)
            out.append({**base, **t, "old": bool(old) and old[0] < t["t1"] and old[1] > t["t0"], "events": [e for e in ev if overlaps(e["t0"], e["t1"], t)]})
        return out
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return [{**base, "error": f"{type(exc).__name__}: {exc}"}]


def seizures(root):
    """{file name: [(start, end)]} for both databases, the doubtful ones too."""
    from neurolens.datasets.aubmc import AubmcClient
    from neurolens.datasets.siena import parse_siena_seizure_list

    out = {}
    if Path(root).name == "aubmc":
        ann = AubmcClient(root).annotations()
    else:
        ann = [a for p in Path(root).glob("*/Seizures-list-*.txt") for a in parse_siena_seizure_list(p.read_text(errors="replace"), p.parent.name)]
    for a in ann:
        out.setdefault(plain(a.file), []).extend((s.onset_s, s.offset_s) for s in [*a.seizures, *a.ambiguous])
    return out


def near(e, sz):
    return any(e["t0"] < b + AFTER_S and e["t1"] > a - BEFORE_S for a, b in sz)


def plain(name):
    """File name for the comparison with the seizure lists of Siena, which misspell some: PNO6-1, PN01, PN11-."""
    n = Path(name).name.lower().removesuffix(".edf").replace("pno", "pn0").rstrip("-.")
    return n + "-1" if n in ("pn01", "pn11") else n


def of_file(name, sz):
    """Seizures of a file, or None when the lists do not name it."""
    return sz.get(plain(name))


def rate(k, hours, seed=0):
    """marks per hour with the 95% interval by resampling the patients; k, hours: {patient: value}"""
    p, rng = sorted(hours), np.random.default_rng(seed)
    a, b = np.array([k.get(q, 0) for q in p], float), np.array([hours[q] for q in p])
    i = rng.integers(0, len(p), (4000, len(p)))
    r = a[i].sum(1) / b[i].sum(1)
    return [round(float(v), 3) for v in (a.sum() / b.sum(), *np.percentile(r, [2.5, 97.5]))] + [int(a.sum()), round(float(b.sum()), 1)]


def summary(folder, roots, out_file):
    from neurolens.layer4_detect.periodic_discharges import merge_chains

    _, model = setup()
    review, critical = model.meta["review_threshold"], model.meta["critical_threshold"]
    rd = lambda f: [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []  # noqa: E731
    out, hours, marks_ = {"errors": [], "missing_channels": [], "no_seizure_list": []}, {}, []
    new_piece, old_piece = {}, {}
    for name, root in roots.items():
        rows, sz = rd(folder / f"{name}.jsonl"), seizures(root)
        out["errors"] += [r for r in rows if "error" in r]
        out["missing_channels"] += sorted({r["file"] for r in rows if "missing" in r})
        rows = [r for r in rows if "chains" in r]
        for f in sorted({r["file"] for r in rows}):
            rr, z = [r for r in rows if r["file"] == f], of_file(f, sz)
            p = rr[0]["patient"]
            if z is None:
                out["no_seizure_list"].append(f)
                z = []
            hours[p] = hours.get(p, 0) + max(r["t1"] for r in rr) / 3600
            found = [c for r in rr for c in r["chains"] if c["score"] >= review]
            marks_ += [{"set": name, "patient": p, "file": f, "t0": round(e["t0"], 1), "t1": round(e["t1"], 1), "hz": round(e["hz"], 1), "side": e["side"],
                        "score": round(e["score"], 2), "red": bool(e["score"] >= critical), "near_seizure": near(e, z)} for e in (merge_chains(found) if found else [])]
            for r in rr:
                if not near(r, z):
                    new_piece.setdefault(p, []).append(any(c["score"] >= critical for c in r["chains"]))
                    old_piece.setdefault(p, []).append(any(o["iic"] for o in r["old"]))
    count = lambda f: {p: sum(1 for m in marks_ if m["patient"] == p and f(m)) for p in hours}  # noqa: E731
    out["hours"] = {p: round(h, 1) for p, h in hours.items()}
    out["red_per_hour"] = rate(count(lambda m: m["red"] and not m["near_seizure"]), hours)
    out["any_per_hour"] = rate(count(lambda m: not m["near_seizure"]), hours)
    out["near_seizures"] = {"red": sum(m["red"] for m in marks_ if m["near_seizure"]), "any": sum(m["near_seizure"] for m in marks_)}
    out["by_patient"] = {p: {"hours": round(hours[p], 1), "red": count(lambda m: m["red"] and not m["near_seizure"])[p],
                             "any": count(lambda m: not m["near_seizure"])[p]} for p in sorted(hours)}
    flat = lambda d: [{"p": p, "v": v} for p, vs in d.items() for v in vs]  # noqa: E731
    out["pieces_with_red"] = {"second_detector": share(flat(new_piece), lambda r: r["v"], "p"), "first_detector": share(flat(old_piece), lambda r: r["v"], "p")}
    im = [r for name in roots for r in rd(folder / f"imitation_{name}.jsonl")]
    out["errors"] += [r for r in im if "error" in r]
    im = [r for r in im if "kind" in r]
    if im:
        for r in im:
            r["patient"] = r.get("patient") or r["bg"]
        real = [r for r in im if r["kind"] == "real"]
        vis = [r for r in real if r["uv"] / r["level"] >= VISIBLE and r["dur"] >= 10]
        faint = [r for r in real if r["uv"] / r["level"] < VISIBLE and r["dur"] >= 10]
        three = lambda g, by: {"red": share(g, lambda r: any(e["red"] for e in r["events"]), by), "any": share(g, lambda r: bool(r["events"]), by),  # noqa: E731
                               "first_detector": share(g, lambda r: r["old"], by)}
        out["imitation"] = {"real_visible": three(vis, "patient"), "real_visible_by_background": three(vis, "bg"), "real_faint": three(faint, "patient"),
                            "drawn_visible": three([r for r in im if r["kind"] == "synth" and r["uv"] / r["level"] >= VISIBLE and r["dur"] >= 10], "bg"),
                            "control": three([r for r in im if r["kind"] == "ctrl"], "bg")}
        m = out["imitation"]
        out["decision"] = {"L1_red_per_hour": out["red_per_hour"][0] <= .5 and out["red_per_hour"][2] <= 1.0, "L2_any_per_hour": out["any_per_hour"][0] <= 2.0,
                           "L3_real_red": m["real_visible"]["red"][0] >= .5 and m["real_visible"]["red"][1] > m["real_visible"]["first_detector"][2],
                           "L4_real_any": m["real_visible"]["any"][0] >= .7, "L5_control": m["control"]["any"][0] <= .08 and m["control"]["red"][0] <= .03}
    out["marks"] = marks_
    Path(out_file).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "marks"}, ensure_ascii=False))


def main(argv):
    import pyedflib

    from neurolens.layer4_detect.periodic_discharges import pieces

    data = Path(__file__).resolve().parents[1] / "data"
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else None
    if argv[0] == "summary":
        folder = Path(argv[1])
        roots = {n: r for n, r in (("siena", root or data / "physionet/siena"), ("aubmc", Path(argv[argv.index("--aubmc") + 1]) if "--aubmc" in argv else data / "aubmc")) if (folder / f"{n}.jsonl").exists()}
        return summary(folder, roots, argv[2])
    kind, name, folder = argv[0], argv[1], Path(argv[2])
    root = root or data / {"siena": "physionet/siena", "aubmc": "aubmc"}[name]
    folder.mkdir(parents=True, exist_ok=True)
    src, dst = folder / f"{name}.jsonl", folder / f"{'imitation_' if kind == 'imitation' else ''}{name}.jsonl"
    rows = [json.loads(x) for x in dst.read_text().splitlines()] if dst.exists() else []
    length = {}
    for p in sorted(root.rglob("*.edf")):
        r = pyedflib.EdfReader(str(p))
        length[p] = float(r.getFileDuration())
        r.close()
    if kind == "imitation":
        sz, by, done = seizures(root), {}, {(r["file"], r["piece"], r["variant"]) for r in rows}
        path = {p.name: p for p in length}
        for r in map(json.loads, src.read_text().splitlines()):
            if "chains" in r and not near(r, of_file(r["file"], sz) or []):
                by.setdefault(r["patient"], []).append(r)
        todo = []
        for q in sorted(by):
            pick = np.random.default_rng([SEED, sum(map(ord, q))]).permutation(len(by[q]))[:N_PIECES]
            todo += [(path[r["file"]], r["t0"], r["t1"], length[path[r["file"]]], q, v, argv[3]) for r in (by[q][i] for i in pick) for v in range(N_VARIANTS)
                     if (r["file"], r["t0"], v) not in done]
        fn = imitation
    else:
        done = {(r["file"], r["t0"]) for r in rows}
        fn, todo = marks, [(p, a, b, d) for p, d in length.items() for a, b in pieces(d) if (p.name, a) not in done]
    print(len(todo), "to do", flush=True)
    with ProcessPoolExecutor(4) as ex, dst.open("a", encoding="utf-8") as o:
        for r in ex.map(fn, todo):
            o.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in (r if isinstance(r, list) else [r]))
            o.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
