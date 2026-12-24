"""Increment 158: the periodic discharge detector of long-term recordings on expert-labelled ICU EEG (Kaggle HMS). Runs on Kaggle, inside
the notebook made by scripts/kaggle_hms_notebook.py: the competition data stay there, only the totals leave (hms_summary.json).

    python assess_periodic_hms.py check DATA OUT      # 40 recordings: is the format as expected
    python assess_periodic_hms.py run DATA OUT        # part 0 of the patients; resumable
    python assess_periodic_hms.py summary OUT

One labelled window per recording (eeg_id): the one with the most votes, the earliest of these. The experts labelled the middle
10 s of a 50 s window. A mark counts when it covers any of these 10 s. Every recording with a heartbeat is also analysed without the
heartbeat step ("raw"): on imitations, discharges that fill the recording were sometimes taken for the pulse and subtracted.
"""
import json
import os
import sys
import warnings
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

if not hasattr(np, "trapezoid"):                # numpy 1.x, still found on Kaggle
    np.trapezoid = np.trapz

FS, N_PARTS, PART = 200.0, 3, 0                 # parts 1 and 2 of the patients are kept closed for the next versions
VOTES = ("seizure", "lpd", "gpd", "lrda", "grda", "other")
MIN_VOTES, CLEAR, NONE = 10, 2 / 3, .1
MAX_MISSING = .2                                # share of empty samples in the labelled window, worst scalp channel
_P = {}


def setup():
    if not _P:
        import yaml
        from neurolens.contracts.config import FilterConfig, Thresholds
        from neurolens.layer4_detect.ml_ictal import load_model

        root = Path(os.environ.get("NEUROLENS_ROOT", Path(__file__).resolve().parents[1]))
        rd = lambda n: yaml.safe_load((root / "configs" / n).read_text(encoding="utf-8"))  # noqa: E731
        _P["filters"], _P["thr"] = FilterConfig(**rd("filters.yaml")), Thresholds(**rd("thresholds.yaml"))
        _P["model"] = load_model(root / _P["thr"].periodic_routine_model)
    return _P["filters"], _P["thr"], _P["model"]


def part_of(patient) -> int:
    return zlib.crc32(str(int(patient)).encode()) % N_PARTS


def windows(data):
    """One labelled window of every recording of this part of the patients."""
    import pandas as pd

    t = pd.read_csv(Path(data) / "train.csv")
    need = ["eeg_id", "eeg_sub_id", "eeg_label_offset_seconds", "patient_id", *(f"{v}_vote" for v in VOTES)]
    if missing := [c for c in need if c not in t.columns]:
        raise SystemExit(f"В train.csv нет столбцов {missing}. Есть: {list(t.columns)}")
    t = t[t["patient_id"].map(part_of) == PART].copy()
    t["n_votes"] = t[[f"{v}_vote" for v in VOTES]].sum(axis=1)
    t = t.sort_values(["eeg_id", "n_votes", "eeg_sub_id"], ascending=[True, False, True]).drop_duplicates("eeg_id")
    return [{"eeg": int(r.eeg_id), "patient": int(r.patient_id), "t": float(r.eeg_label_offset_seconds),
             "votes": [int(getattr(r, f"{v}_vote")) for v in VOTES]} for r in t.itertuples()]


def recording(path, t0):
    """(UnifiedSignal in uV, share of empty samples in the labelled window, worst scalp channel)"""
    import pandas as pd
    from neurolens.contracts.signal import UnifiedSignal
    from neurolens.layer4_detect.periodic_discharges import CHANNELS

    d = pd.read_parquet(path)
    names = {str(c).strip().upper(): c for c in d.columns}
    if missing := [c for c in CHANNELS if c not in names]:
        raise ValueError(f"no channels {missing}; there are {list(d.columns)}")
    ecg = next((c for c in ("EKG", "ECG") if c in names), None)
    use = [*CHANNELS, *([ecg] if ecg else [])]
    x = np.array(d[[names[c] for c in use]], dtype=np.float64).T
    a, b = int(t0 * FS), int((t0 + 50) * FS)
    if b > x.shape[1] + FS:
        raise ValueError(f"the labelled window ends at {t0 + 50:.0f} s, the recording at {x.shape[1] / FS:.0f} s")
    empty = float(np.isnan(x[:19, a:b]).mean(1).max())
    at = np.arange(x.shape[1])
    for v in x:
        bad = np.isnan(v)
        if bad.any():
            v[bad] = np.interp(at[bad], at[~bad], v[~bad]) if (~bad).any() else 0.0
    shown = [c.capitalize() if c.startswith("FP") else c.replace("Z", "z") for c in CHANNELS] + (["ECG"] if ecg else [])
    return UnifiedSignal(signal=x.astype(np.float32), sampling_rate_hz=FS, channel_names=shown), empty


def analyse(item):
    from neurolens.layer2_preprocess.artifacts import flag_artifacts
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer2_preprocess.reref import rereference
    from neurolens.layer4_detect import periodic_discharges as shapes
    from neurolens.layer4_detect.periodic import PeriodicPatternDetector

    w, folder = item
    try:
        filters, thr, model = setup()
        sig, empty = recording(Path(folder) / f"{w['eeg']}.parquet", w["t"])
        base = {**w, "seconds": sig.signal.shape[1] / FS, "empty": round(empty, 3)}
        if empty > MAX_MISSING:
            return {**base, "unreadable": True}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = apply_filters(sig, filters)
            art = flag_artifacts(f, mains_hz=filters.notch_hz)
            avg = rereference(f, scheme="average")
            x = shapes.prepare(avg)
            beat, find = [], shapes.find_heartbeat

            def marks(finder, qrs):
                shapes.find_heartbeat = finder
                try:
                    found = shapes.find_chains_long(x, shapes.heart_band(None), qrs)
                finally:
                    shapes.find_heartbeat = find
                for c, s in zip(found, model.decision(np.array([c["x"] for c in found])) if found else []):
                    c["score"] = float(s)
                events = shapes.merge_chains([c for c in found if c["score"] >= model.meta["review_threshold"]])
                return ([[round(c["t0"], 1), round(c["t1"], 1), round(c["hz"], 2), round(c["score"], 2)] for c in found if c["score"] > 0],
                        [[round(e["t0"], 1), round(e["t1"], 1), round(float(e["hz"]), 2), round(e["score"], 2), e["side"]] for e in events])

            chains, events = marks(lambda *a: beat.append(find(*a)) or beat[-1], art.ecg_qrs_times_s if art.ecg_present else None)
            kind = "ecg" if not beat else "eeg" if any(q is not None for q in beat) else "none"
            raw = (chains, events) if kind == "none" else marks(lambda *a: None, None)

            class NoFeatures:
                channel_summary = {}

            old = PeriodicPatternDetector()._periodic_discharges(avg, NoFeatures, thr, None)
        a, b = int(w["t"] * shapes.FS), int((w["t"] + 50) * shapes.FS)
        return {**base, "level": round(float(np.median(np.std(x[:, a:b], axis=1))), 2),
                "beat": kind, "chains": chains, "events": events, "raw_chains": raw[0], "raw_events": raw[1],
                "old": [[e.t_start, e.t_end, bool(e.acns.iic)] for e in old]}
    except Exception as exc:  # noqa: BLE001 - counted in the result
        return {**w, "error": f"{type(exc).__name__}: {exc}"[:300]}


# -- totals ---------------------------------------------------------------
def share(rows, f, n_boot=1000):
    """[share, 95% interval by resampling the patients, k, n, patients]"""
    if not rows:
        return None
    k, n = {}, {}
    for r in rows:
        k[r["patient"]], n[r["patient"]] = k.get(r["patient"], 0) + bool(f(r)), n.get(r["patient"], 0) + 1
    a, b = np.array(list(k.values()), float), np.array(list(n.values()), float)
    i = np.random.default_rng(0).integers(0, a.size, (n_boot, a.size))
    p = a[i].sum(1) / b[i].sum(1)
    return [round(float(v), 3) for v in (a.sum() / b.sum(), *np.percentile(p, [2.5, 97.5]))] + [int(a.sum()), int(b.sum()), a.size]


def auc(pos, neg):
    from scipy.stats import rankdata

    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc_interval(pos, neg, key="chains", n_boot=300):
    if not pos or not neg:
        return None
    g, rng = {}, np.random.default_rng(0)
    for y, rows in ((1, pos), (0, neg)):
        for r in rows:
            g.setdefault(r["patient"], []).append((y, best(r, key)))
    g, out = list(g.values()), []
    for _ in range(n_boot):
        q = np.array([v for i in rng.integers(0, len(g), len(g)) for v in g[i]])
        if 0 < q[:, 0].sum() < len(q):
            out.append(auc(q[q[:, 0] == 1, 1], q[q[:, 0] == 0, 1]))
    return [round(float(v), 3) for v in (auc([best(r, key) for r in pos], [best(r, key) for r in neg]), *np.percentile(out, [2.5, 97.5]))]


def meets(r, e, whole=False):
    """The mark covers any of the labelled 10 s (or of the 50 s window)."""
    a, b = (r["t"], r["t"] + 50) if whole else (r["t"] + 20, r["t"] + 30)
    return e[0] < b and e[1] > a


def best(r, key="chains"):
    """Score of the best chain over the labelled 10 s; 0 when there is none."""
    return max([c[3] for c in r.get(key, []) if meets(r, c)], default=0.0)


def groups(rows):
    """{name: recordings} by the votes of the experts"""
    n = lambda r: sum(r["votes"])  # noqa: E731
    v = lambda r, *k: sum(r["votes"][VOTES.index(q)] for q in k) / n(r)  # noqa: E731
    many = [r for r in rows if n(r) >= MIN_VOTES]
    out = {"pd": [r for r in many if v(r, "lpd", "gpd") >= CLEAR], "no_pd": [r for r in many if v(r, "lpd", "gpd") <= NONE]}
    out.update({k: [r for r in many if v(r, k) >= CLEAR] for k in VOTES})
    out["pd_few_votes"] = [r for r in rows if 0 < n(r) < MIN_VOTES and v(r, "lpd", "gpd") >= CLEAR]
    return out


def summary(folder):
    _, _, model = setup()
    review, critical = model.meta["review_threshold"], model.meta["critical_threshold"]
    rows = [json.loads(x) for x in (Path(folder) / "hms_details.jsonl").read_text().splitlines()]
    bad = [r for r in rows if "error" in r]
    rows = [{**r, "unreadable": True, "seconds": float("nan")} if "error" in r else r for r in rows]
    ok = [r for r in rows if "error" not in r]
    red = lambda r, k="events": any(e[3] >= critical and meets(r, e) for e in r.get(k, []))  # noqa: E731
    any_ = lambda r, k="events": any(meets(r, e) for e in r.get(k, []))  # noqa: E731
    old = lambda r: any(meets(r, e) for e in r.get("old", []))  # noqa: E731
    old_red = lambda r: any(e[2] and meets(r, e) for e in r.get("old", []))  # noqa: E731
    table = lambda q: {"red": share(q, red), "any": share(q, any_), "any_in_50_s": share(q, lambda r: any(meets(r, e, True) for e in r.get("events", []))),  # noqa: E731
                       "old_red": share(q, old_red), "old_any": share(q, old),
                       "raw_red": share(q, lambda r: red(r, "raw_events")), "raw_any": share(q, lambda r: any_(r, "raw_events"))}
    g = groups(rows)
    # an unreadable recording (or one with an error) counts as "not found" among discharges and is left out where false marks are counted
    seen = {k: v if k in ("pd", "lpd", "gpd", "pd_few_votes") else [r for r in v if "unreadable" not in r] for k, v in g.items()}
    out = {"archive": os.environ.get("NEUROLENS_ARCHIVE"), "recordings": len(rows), "patients": len({r["patient"] for r in rows}), "part": [PART, N_PARTS], "errors": len(bad),
           "error_kinds": {}, "unreadable": {k: sum("unreadable" in r for r in v) for k, v in g.items()},
           "seconds": np.percentile([r["seconds"] for r in ok], [0, 25, 50, 75, 100]).tolist() if ok else None,
           "level_uv": np.percentile([r["level"] for r in ok if "level" in r], [5, 25, 50, 75, 95]).tolist() if ok else None,
           "beat": {k: {b: sum(r.get("beat") == b for r in v) for b in ("ecg", "eeg", "none")} for k, v in g.items()},
           "groups": {k: table(v) for k, v in seen.items()}}
    for r in bad:
        k = r["error"][:120]
        out["error_kinds"][k] = out["error_kinds"].get(k, 0) + 1
    out["error_kinds"] = dict(sorted(out["error_kinds"].items(), key=lambda a: -a[1])[:8])
    pos, neg = [r for r in seen["pd"] if "unreadable" not in r], seen["no_pd"]
    out["auc"], out["auc_raw"] = auc_interval(pos, neg), auc_interval(pos, neg, "raw_chains")
    edges = [0, .01, 1, 1.5, 2, 2.4, 2.8, 3.2, 3.7, 4.2, 5, 6, 99]
    out["score_edges"] = edges
    out["scores"] = {k: np.histogram([best(r) for r in v if "unreadable" not in r], edges)[0].tolist() for k, v in g.items()}
    cuts = {"length_up_to_60_s": lambda r: r["seconds"] <= 60, "length_60_300_s": lambda r: 60 < r["seconds"] <= 300, "length_over_300_s": lambda r: r["seconds"] > 300,
            "beat_from_eeg": lambda r: r.get("beat") == "eeg", "beat_from_ecg": lambda r: r.get("beat") == "ecg", "no_beat": lambda r: r.get("beat") == "none",
            "level_up_to_5_uv": lambda r: r.get("level", 99) <= 5, "level_5_15_uv": lambda r: 5 < r.get("level", 99) <= 15, "level_over_15_uv": lambda r: 15 < r.get("level", 0)}
    out["cuts"] = {k: {n: table([r for r in seen[n] if f(r)]) for n in ("pd", "no_pd")} for k, f in cuts.items()}
    side = lambda r: next((e[4] for e in sorted(r["events"], key=lambda e: -e[3]) if meets(r, e)), None)  # noqa: E731
    out["side"] = {k: {str(s): sum(side(r) == s for r in g[k] if r.get("events") is not None) for s in ("left", "right", "bilateral_independent", "generalized", None)}
                   for k in ("lpd", "gpd")}
    out["rate_hz"] = {k: np.percentile(h, [10, 50, 90]).tolist() if (h := [e[2] for r in g[k] for e in r.get("events", []) if meets(r, e)]) else None for k in ("lpd", "gpd", "no_pd")}
    p, q = out["groups"]["pd"], out["groups"]["no_pd"]
    if p["any"] and q["any"]:
        out["decision"] = {"K1_any": p["any"][0] >= .6 and p["any"][1] >= .5, "K2_red": p["red"][0] >= .4, "K3_false_any": q["any"][0] <= .15 and q["any"][2] <= .20,
                           "K4_false_red": q["red"][0] <= .10, "K5_better_than_old": p["any"][0] - q["any"][0] > p["old_any"][0] - q["old_any"][0]}
    (Path(folder) / "hms_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


def main(argv):
    if argv[0] == "summary":
        return print(json.dumps(summary(argv[1])["groups"], ensure_ascii=False))
    kind, data, folder = argv[0], Path(argv[1]), Path(argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    todo = windows(data)
    if kind == "check":
        pick = np.random.default_rng(158).permutation(len(todo))[:40]
        rows = [analyse((todo[i], data / "train_eegs")) for i in pick[:4]]
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            rows += list(ex.map(analyse, [(todo[i], data / "train_eegs") for i in pick[4:]]))
        bad = [r["error"] for r in rows if "error" in r]
        level = [r["level"] for r in rows if "level" in r]
        print(f"Записей в этой части: {len(todo)}. Проверено {len(rows)}, ошибок {len(bad)}, нечитаемых {sum('unreadable' in r for r in rows)}, "
              f"амплитуда (мкВ) {np.median(level) if level else float('nan'):.1f}")
        if len(bad) > 4 or not level or not 1 < np.median(level) < 200:
            raise SystemExit("ФОРМАТ НЕ ТОТ, что ожидался. Пришлите этот текст:\n" + "\n".join(sorted(set(bad))[:5]))
        return print("ВСЁ В ПОРЯДКЕ, можно запускать полный прогон")
    dst = folder / "hms_details.jsonl"
    done = {json.loads(x)["eeg"] for x in dst.read_text().splitlines()} if dst.exists() else set()
    todo = [w for w in todo if w["eeg"] not in done]
    print(f"Осталось записей: {len(todo)}", flush=True)
    with ProcessPoolExecutor(os.cpu_count()) as ex, dst.open("a", encoding="utf-8") as o:
        for n, r in enumerate(ex.map(analyse, [(w, data / "train_eegs") for w in todo], chunksize=4), 1):
            o.write(json.dumps(r) + "\n")
            if n % 250 == 0:
                o.flush()
                print(f"{n} из {len(todo)}", flush=True)
    s = summary(folder)
    print("ГОТОВО. Файл для отправки: hms_summary.json. Записей", s["recordings"], "ошибок", s["errors"])


if __name__ == "__main__":
    main(sys.argv[1:])
