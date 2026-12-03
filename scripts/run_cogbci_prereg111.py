"""Increment 111 (pre-registered: docs/preregistration_increment111.md): does the visit-comparison marker (▲) separate same-state pairs
from eyes-closed -> eyes-open pairs on COG-BCI?

    PYTHONPATH=src:scripts python scripts/run_cogbci_prereg111.py run OUT.jsonl [--workers 3]
    PYTHONPATH=src:scripts python scripts/run_cogbci_prereg111.py assess OUT.jsonl OUT.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
WIN_S, MIN_CLEAN = 4.0, 12
POST = {"occipital", "parietal"}


def rec_series(zf, sub, ses, name):
    """Product-style regional series of one record (same reading/filters as increment 105); None if not eligible."""
    import tempfile

    from run_cogbci_prereg105 import member

    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.layer3_features.regional import regional_series
    from neurolens.pipeline.config_loader import load_configs
    with tempfile.TemporaryDirectory() as d:
        for ext in ("set", "fdt"):
            Path(d, f"{name}.{ext}").write_bytes(zf.read(member(zf, sub, ses, "eeg", f"{name}.{ext}")))
        sig = ingest(Path(d) / f"{name}.set")
    sig = apply_filters(sig, load_configs().filters)
    ser = regional_series(sig.signal, list(sig.channel_names), sig.sampling_rate_hz, win_s=WIN_S, min_win_s=WIN_S)
    clean = sum(1 for a in ser["artefact"] if not a)
    if len(ser["channels"]) < 8 or clean < MIN_CLEAN:
        return None, {"eligible": False, "why": f"n_std={len(ser['channels'])},clean={clean}"}
    return ser, {"eligible": True, "n_std": len(ser["channels"]), "clean": clean}


def one(sub):
    from cogbci_zip import open_subject

    from neurolens.outputs.phase4 import compare_series
    out = []
    try:
        zf = open_subject(sub)
        S = {}
        for ses in (1, 2, 3):
            for tag, name in (("EC", "RS_Beg_EC"), ("EO", "RS_Beg_EO"), ("ECend", "RS_End_Ec")):
                try:
                    S[(tag, ses)] = rec_series(zf, sub, ses, name)
                except Exception as exc:  # noqa: BLE001
                    S[(tag, ses)] = (None, {"eligible": False, "why": "error:" + repr(exc)[:100]})
        pairs = [("N_EC", ("EC", i), ("EC", j), i, j) for i in (1, 2, 3) for j in (1, 2, 3) if i < j]
        pairs += [("N_EO", ("EO", i), ("EO", j), i, j) for i in (1, 2, 3) for j in (1, 2, 3) if i < j]
        pairs += [("C", ("EC", i), ("EO", i), i, i) for i in (1, 2, 3)]
        pairs += [("EC_end", ("EC", i), ("ECend", i), i, i) for i in (1, 2, 3)]
        for kind, ka, kb, i, j in pairs:
            (sa, ia), (sb, ib) = S[ka], S[kb]
            r = {"sub": sub, "kind": kind, "i": i, "j": j, "ia": ia, "ib": ib}
            if sa is not None and sb is not None:
                try:
                    c = compare_series(sa, sb)
                    r["cells"] = c["cells"]; r["warnings"] = c["warnings"]
                except Exception as exc:  # noqa: BLE001
                    r["error"] = repr(exc)[:100]
            out.append(r)
    except Exception as exc:  # noqa: BLE001
        out.append({"sub": sub, "kind": "error", "error": repr(exc)[:150]})
    return out


# ------------------------------------------------------------------ assessment (pure functions: tested on synthetic data)
def _up(c, factor):
    return abs(c["d_log10"]) > factor * c["drift"]


def pair_metrics(cells, kind, factor=2.0):
    cs = [c for c in cells]
    if not cs:
        return None
    up_all = float(np.mean([_up(c, factor) for c in cs]))
    post = [c for c in cs if c["region"] in POST and c["band"] == "alpha"]
    if not post:
        return None
    up_post = float(np.mean([_up(c, factor) for c in post]))
    hit = float(np.mean([_up(c, factor) and c["d_log10"] < 0 for c in post]))
    return {"up_all": up_all, "up_post": up_post, "hit": hit}


def by_participant(rows, kind, key, factor=2.0):
    out = {}
    for r in rows:
        if r.get("kind") == kind and r.get("cells"):
            m = pair_metrics(r["cells"], kind, factor)
            if m:
                out.setdefault(r["sub"], []).append(m[key])
    return {s: float(np.mean(v)) for s, v in out.items()}


def boot_mean(vals, n=2000, seed=0, level=95.0):
    v = np.asarray(list(vals), float)
    rng = np.random.default_rng(seed)
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    a = (100 - level) / 2
    return float(v.mean()), [round(float(np.percentile(bs, a)), 3), round(float(np.percentile(bs, 100 - a)), 3)]


def main_hypotheses(rows, factor=2.0):
    n_up = by_participant(rows, "N_EC", "up_all", factor)
    c_hit = by_participant(rows, "C", "hit", factor)
    n_post = by_participant(rows, "N_EC", "up_post", factor)
    res = {}
    if n_up:
        m, ci = boot_mean(n_up.values())
        res["H1"] = {"n_participants": len(n_up), "mean_up_all_null": round(m, 3), "ci95": ci, "ok": bool(m <= 0.10 and ci[1] <= 0.15)}
    if c_hit:
        m, ci = boot_mean(c_hit.values())
        res["H2"] = {"n_participants": len(c_hit), "mean_hit_C": round(m, 3), "ci95": ci, "ok": bool(m >= 0.80 and ci[0] >= 0.70)}
    both = sorted(set(c_hit) & set(n_post))
    if both:
        diff = [c_hit[s] - n_post[s] for s in both]
        m, ci = boot_mean(diff)
        res["H3"] = {"n_participants": len(both), "mean_diff": round(m, 3), "ci95": ci, "ok": bool(m >= 0.50 and ci[0] > 0.30)}
    ok = lambda k: res.get(k, {}).get("ok", False)  # noqa: E731
    res["decision"] = "confirmed" if ok("H1") and ok("H2") and ok("H3") else "sensitive_but_unspecific" if ok("H2") else "not_confirmed"
    return res


def h4(rows, min_pairs=10):
    """Odd participants derive q95 of |d| per (region, side, band) from null pairs; even participants test coverage and sensitivity."""
    der = {}
    for r in rows:
        if r.get("kind") == "N_EC" and r.get("cells") and r["sub"] % 2 == 1:
            for c in r["cells"]:
                der.setdefault((c["region"], c["side"], c["band"]), []).append(abs(c["d_log10"]))
    q95 = {k: float(np.percentile(v, 95)) for k, v in der.items() if len(v) >= min_pairs}
    cov, sens = {}, {}
    for r in rows:
        if not r.get("cells") or r["sub"] % 2 == 1:
            continue
        if r["kind"] == "N_EC":
            v = [abs(c["d_log10"]) <= q95[(c["region"], c["side"], c["band"])] for c in r["cells"] if (c["region"], c["side"], c["band"]) in q95]
            if v:
                cov.setdefault(r["sub"], []).append(np.mean(v))
        if r["kind"] == "C":
            v = [abs(c["d_log10"]) > q95[(c["region"], c["side"], c["band"])] and c["d_log10"] < 0 for c in r["cells"]
                 if c["region"] in POST and c["band"] == "alpha" and (c["region"], c["side"], c["band"]) in q95]
            if v:
                sens.setdefault(r["sub"], []).append(np.mean(v))
    out = {"n_keys": len(q95), "n_derivation_pairs": int(sum(1 for r in rows if r.get("kind") == "N_EC" and r.get("cells") and r["sub"] % 2 == 1))}
    if cov:
        m, ci = boot_mean([np.mean(v) for v in cov.values()])
        out["H4a"] = {"n_participants": len(cov), "mean_coverage": round(m, 3), "ci95": ci, "ok": bool(m >= 0.90 and ci[0] >= 0.85)}
    if sens:
        m, ci = boot_mean([np.mean(v) for v in sens.values()])
        out["H4b"] = {"n_participants": len(sens), "mean_sensitivity": round(m, 3), "ci95": ci, "ok": bool(m >= 0.80 and ci[0] >= 0.70)}
    out["q95_corridor_ok"] = bool(out.get("H4a", {}).get("ok") and out.get("H4b", {}).get("ok"))
    return out


def assess(rows):
    res = {"primary": main_hypotheses(rows), "H4": h4(rows)}
    res["exploratory"] = {
        f"factor_{f}": {k: v for k, v in main_hypotheses(rows, f).items() if k != "decision"} for f in (1.5, 3.0)}
    nz = by_participant(rows, "N_EO", "up_all")
    res["exploratory"]["null_EO_mean_up_all"] = round(float(np.mean(list(nz.values()))), 3) if nz else None
    ce = by_participant(rows, "EC_end", "up_all")
    res["exploratory"]["EC_begin_vs_end_mean_up_all"] = round(float(np.mean(list(ce.values()))), 3) if ce else None
    kinds = {}
    for r in rows:
        k = r.get("kind")
        kinds.setdefault(k, {"pairs": 0, "with_cells": 0})
        kinds[k]["pairs"] += 1
        kinds[k]["with_cells"] += int(bool(r.get("cells")))
    res["pairs"] = kinds
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        out = Path(sys.argv[2])
        done = {json.loads(l)["sub"] for l in out.read_text().splitlines()} if out.exists() else set()
        todo = [s for s in range(1, 30) if s not in done]
        with ProcessPoolExecutor(w) as ex, open(out, "a") as fh:
            for res in ex.map(one, todo):
                for r in res:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
    else:
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        res = assess(rows)
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
