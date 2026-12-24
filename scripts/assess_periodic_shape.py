"""Increment 156: check of the detector of repeating shapes (docs/preregistration_increment156.md, amendment 1).

    PYTHONPATH=src:scripts python scripts/assess_periodic_shape.py normals|others|abnormal|imitation DIR [LIB.npz]    # resumable
    PYTHONPATH=src:scripts python scripts/assess_periodic_shape.py rehearsal DIR IN_DIR       # the files of pilot_rehearsal.py fetch
    PYTHONPATH=src:scripts python scripts/assess_periodic_shape.py summary DIR docs/increment156_assess.json

The detector sees the same signal as in the pipeline. ``imitation``: 40 normal recordings that took no part in the training,
4 variants each, 5 trains in a variant; discharges of 18 vepiset patients that nobody has looked at. The first detector
gets every train separately, in the same recording.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

KINDS, VARIANTS, SEED = ("real", "real", "real", "synth", "ctrl"), range(4, 8), 156      # 0-3: the first run, model v1
VISIBLE = 7.0                                   # amplitude of the train / level of the background (SD at 2-30 Hz, median channel)
_P = {}


def setup():
    if not _P:
        from neurolens.layer4_detect.ml_ictal import load_model
        from neurolens.pipeline.config_loader import load_configs

        _P["cfg"] = load_configs()
        _P["model"] = load_model(_P["cfg"].ml_model_path(_P["cfg"].thresholds.periodic_routine_model))
    return _P["cfg"], _P["model"]


def signal(kind, key):
    """(average-reference signal as in the pipeline, artifact report)"""
    from assess_periodic import NMT
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.artifacts import flag_artifacts
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.pipeline.pipeline import rereference

    cfg, _ = setup()
    if kind in ("nmt", "imitation"):
        i, abnormal, age = key
        s = ingest(NMT / ("abnormal" if abnormal else "normal") / f"{i:07d}.edf")
        s = s.with_signal((s.signal * 100).astype(np.float32))
    elif kind == "rehearsal":                                           # the units are already corrected in these files
        s, age = ingest(key[3]), key[2]
    else:
        from assess_record_signal import clients

        s, age = ingest(clients()[kind].fetch(key)), key.age_years
    s = s.model_copy(update={"patient": s.patient.model_copy(update={"age_years": age})})
    f = apply_filters(s, cfg.filters)
    return rereference(f, scheme="average"), flag_artifacts(f, mains_hz=cfg.filters.notch_hz)


def slim(e):
    return {"code": e.code, "side": e.localization.lateralization, "t0": e.t_start, "t1": e.t_end, "hz": e.acns.frequency_hz,
            "red": "periodic_doubt" not in e.metadata, "score": e.evidence[2].value}


def recording(item):
    from neurolens.layer4_detect.periodic_discharges import detect

    kind, key = item
    base = ({"set": kind, "id": key[0], "group": "abnormal" if key[1] else "normal", "age": key[2]} if kind in ("nmt", "rehearsal")
            else {"set": kind, "id": key.subject, "group": key.group, "age": key.age_years})
    try:
        cfg, model = setup()
        sig, art = signal(kind, key)
        ev = detect(sig, model, cfg.thresholds, art.ecg_qrs_times_s if art.ecg_present else None)
        return [{**base, "events": None if ev is None else [slim(e) for e in ev]}]
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return [{**base, "error": f"{type(exc).__name__}: {exc}"}]


def first_detector(sig, x):
    """Span of the event of the first detector, or None."""
    from neurolens.layer4_detect.periodic import PeriodicPatternDetector

    class NoFeatures:
        channel_summary = {}

    ev = PeriodicPatternDetector()._periodic_discharges(sig.with_signal(x.astype(np.float32)), NoFeatures, setup()[0].thresholds, None)
    return [ev[0].t_start, ev[0].t_end] if ev else None


def imitation(item):
    from neurolens.layer4_detect import periodic_discharges as shapes
    from periodic_imitations import insert, overlaps
    from scipy.signal import resample_poly

    (_, (i, _, age)), variant, lib = item
    try:
        cfg, model = setup()
        sig, _ = signal("imitation", (i, False, age))
        x = shapes.prepare(sig)
        with np.load(lib) as z:
            y, trains, alone = insert(x, np.random.default_rng([SEED, i, variant]), {k: z[k] for k in z.files}, KINDS)
        up = [c.upper() for c in sig.channel_names]
        rows = [up.index(c) for c in shapes.CHANNELS]
        names = [sig.channel_names[r] for r in rows]
        s128 = sig.model_copy(update={"signal": y.astype(np.float32), "channel_names": names, "sampling_rate_hz": shapes.FS})
        ev, out = [slim(e) for e in shapes.detect(s128, model, cfg.thresholds)], []
        from fractions import Fraction

        q = Fraction(int(round(sig.sampling_rate_hz)), int(shapes.FS))
        for t, one in zip(trains, alone):
            add = resample_poly(one, q.numerator, q.denominator, axis=1)[:, :sig.signal.shape[1]]
            full = sig.signal.astype(np.float64).copy()
            full[rows, :add.shape[1]] += add
            old = first_detector(sig, full)
            out.append({"id": i, "variant": variant, **t, "old": bool(old) and old[0] < t["t1"] and old[1] > t["t0"],
                        "events": [e for e in ev if overlaps(e["t0"], e["t1"], t)]})
        return out
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return [{"id": i, "variant": variant, "error": f"{type(exc).__name__}: {exc}"}]


def share(rows, f, by="patient"):
    """[share, 95% interval by resampling the groups, k, n]"""
    if not rows:
        return None
    g = {}
    for r in rows:
        g.setdefault(r[by], []).append(bool(f(r)))
    g, rng = list(g.values()), np.random.default_rng(0)
    b = [np.mean(np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))])) for _ in range(2000)]
    v = np.concatenate(g)
    return [round(float(v.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3), int(v.sum()), int(v.size)]


def summary(folder, dst):
    from assess_periodic import cp

    rd = lambda k: [json.loads(x) for x in (Path(folder) / f"{k}.jsonl").read_text().splitlines()]  # noqa: E731
    out = {"errors": [], "without_19_channels": 0}
    red, mark = (lambda r: any(e["red"] for e in r["events"])), (lambda r: bool(r["events"]))
    for kind in ("normals", "rehearsal", "others", "abnormal"):
        rows = rd(kind)
        out["errors"] += [r for r in rows if "error" in r]
        out["without_19_channels"] += sum(r.get("events", 0) is None for r in rows)
        for g in sorted({(r["set"], r["group"]) for r in rows}):
            q = [r for r in rows if (r["set"], r["group"]) == g and r.get("events") is not None]
            out[f"{kind}:{'/'.join(g)}"] = {"red": cp(sum(map(red, q)), len(q)), "any": cp(sum(map(mark, q)), len(q)),
                                            "red_records": [{"id": r["id"], "age": r["age"], "events": r["events"]} for r in q if red(r)]}
    rows = rd("imitation")
    out["errors"] += [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r and r["dur"] >= 10]
    vis = lambda r: r["uv"] / r["level"] >= VISIBLE  # noqa: E731
    im = out["imitation"] = {}
    for name, q, by in (("real_visible", [r for r in rows if r["kind"] == "real" and vis(r)], "patient"),
                        ("real_visible_17s", [r for r in rows if r["kind"] == "real" and vis(r) and r["dur"] >= 17], "patient"),
                        ("real_faint", [r for r in rows if r["kind"] == "real" and not vis(r)], "patient"),
                        ("drawn_visible", [r for r in rows if r["kind"] == "synth" and vis(r)], "id"),
                        ("drawn_faint", [r for r in rows if r["kind"] == "synth" and not vis(r)], "id"),
                        ("control", [r for r in rows if r["kind"] == "ctrl"], "patient")):
        im[name] = {"red": share(q, red, by), "any": share(q, mark, by), "first_detector": share(q, lambda r: r["old"], by)}
    v = [r for r in rows if r["kind"] == "real" and vis(r)]
    im["real_visible_by_patient"] = {p: [sum(map(red, q)), sum(map(mark, q)), len(q)] for p in sorted({r["patient"] for r in v})
                                     for q in [[r for r in v if r["patient"] == p]]}
    im["real_visible_by_rate"] = {f"{a}-{b}": share([r for r in v if a <= r["hz"] < b], mark) for a, b in ((.4, .8), (.8, 1.5), (1.5, 2.6))}
    hit = [(r, max(r["events"], key=lambda e: e["score"])) for r in rows if r["events"] and r["kind"] != "ctrl"]
    im["rate_within_20pct"] = {k: cp(sum(abs(e["hz"] / r["hz"] - 1) < .2 for r, e in q), len(q)) for k in ("real", "synth")
                               for q in [[x for x in hit if x[0]["kind"] == k]]}
    side = lambda r: "generalized" if r["spread"] == 1.3 else "left" if r["focus"][-1] in "1357" else "right"  # noqa: E731
    im["side_drawn"] = {str(s): cp(sum(e["side"] == side(r) for r, e in q), len(q)) for s in (.45, .7, 1.2, 1.3)
                        for q in [[x for x in hit if x[0]["kind"] == "synth" and x[0]["spread"] == s]] if q}
    healthy = [out[k]["red"] for k in ("others:ds003775/C", "others:ds004504/C")]
    focal = [im["side_drawn"][k] for k in (".45", "0.45", "0.7") if k in im["side_drawn"]]
    out["decision"] = {"H1_red_normals": out["normals:nmt/normal"]["red"][2] <= .03, "H1b_red_new_normals": out["rehearsal:rehearsal/normal"]["red"][0] <= .03,
                        "H2_any_normals": out["normals:nmt/normal"]["any"][2] <= .08,
                       "H3_other_centres": sum(x[3] for x in healthy) <= 7,
                       "H4_real_red": im["real_visible"]["red"][0] >= .5 and im["real_visible"]["red"][1] > im["real_visible"]["first_detector"][2],
                       "H5_real_any": im["real_visible"]["any"][0] >= .7,
                       "H6_control": im["control"]["any"][0] <= .08 and im["control"]["red"][0] <= .03,
                       "H7_rate_and_side": im["rate_within_20pct"]["real"][0] >= .75 and sum(x[3] for x in focal) >= .9 * sum(x[4] for x in focal)}
    Path(dst).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: ({a: b for a, b in v.items() if a != "red_records"} if isinstance(v, dict) else v) for k, v in out.items()}, ensure_ascii=False, indent=0))


def rehearsal(folder):
    from assess_periodic import labels

    ids, lab = json.loads((Path(__file__).resolve().parents[1] / "docs/increment152_ids.json").read_text())["record_ids"], labels()
    return [("rehearsal", (i, lab[i].abnormal, lab[i].age_years, str(Path(folder) / f"eeg_{n:04d}.edf"))) for n, i in enumerate(ids, 1)]


def main(argv):
    from assess_periodic import items

    kind, folder = argv[0], Path(argv[1])
    if kind == "summary":
        return summary(folder, argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / f"{kind}.jsonl"
    rows = [json.loads(x) for x in dst.read_text().splitlines()] if dst.exists() else []
    if kind == "imitation":
        done = {(r["id"], r["variant"]) for r in rows}
        fn, todo = imitation, [(k, v, argv[2]) for v in VARIANTS for k in items(kind) if (k[1][0], v) not in done]
    else:
        done = {(r["set"], r["id"]) for r in rows}
        fn, todo = recording, [x for x in (rehearsal(argv[2]) if kind == "rehearsal" else items(kind))
                           if (x[0], x[1][0] if x[0] in ("nmt", "rehearsal") else x[1].subject) not in done]
    print(len(todo), "to do", flush=True)
    with ProcessPoolExecutor(4) as ex, dst.open("a", encoding="utf-8") as o:
        for r in ex.map(fn, todo):
            o.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in r)
            o.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
