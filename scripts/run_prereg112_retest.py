"""Increment 112 (pre-registered: docs/preregistration_increment112.md): marker (▲) specificity / sensitivity on long records.
Part A: OpenNeuro ds004148 (test-retest, 3 sessions, EC/EO 5 min); part B: ds004902 (EC -> EO in the NS session).

    PYTHONPATH=src:scripts python scripts/run_prereg112_retest.py run148 OUT.jsonl [--workers 3]
    PYTHONPATH=src:scripts python scripts/run_prereg112_retest.py run902 OUT.jsonl [--workers 3]
    PYTHONPATH=src:scripts python scripts/run_prereg112_retest.py assess OUT148.jsonl OUT902.jsonl OUT.json
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cogbci_prereg111 as r111  # noqa: E402  (pair metrics, bootstrap)

B148 = "https://s3.amazonaws.com/openneuro.org/ds004148"
B902 = "https://s3.amazonaws.com/openneuro.org/ds004902"
MIN_CLEAN, WIN_S = 20, 10.0
POST = r111.POST


def _dl(url, dest):
    subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "4", "-o", str(dest), url], check=True)


def series_of(sig, win_s, t_max=None, min_clean=MIN_CLEAN):
    from neurolens.layer3_features.regional import regional_series
    x = sig.signal if t_max is None else sig.signal[:, : int(t_max * sig.sampling_rate_hz)]
    ser = regional_series(x, list(sig.channel_names), sig.sampling_rate_hz, win_s=win_s, min_win_s=min(win_s, 4.0))
    clean = sum(1 for a in ser["artefact"] if not a)
    if len(ser["channels"]) < 8 or clean < min_clean:
        return None, {"eligible": False, "why": f"n_std={len(ser['channels'])},clean={clean}"}
    return ser, {"eligible": True, "n_std": len(ser["channels"]), "clean": clean}


def load148(sub, ses, task):
    from neurolens.layer1_ingest.registry import ingest
    from neurolens.layer2_preprocess.filters import apply_filters
    from neurolens.pipeline.config_loader import load_configs
    stem = f"sub-{sub:02d}_ses-session{ses}_task-{task}_eeg"
    with tempfile.TemporaryDirectory() as d:
        for ext in ("vhdr", "vmrk", "eeg"):
            _dl(f"{B148}/sub-{sub:02d}/ses-session{ses}/eeg/{stem}.{ext}", Path(d) / f"{stem}.{ext}")
        sig = ingest(Path(d) / f"{stem}.vhdr")
    return apply_filters(sig, load_configs().filters)


def load902(sub, ses, cond):
    from neurolens.layer1_ingest.registry import ingest
    stem = f"{sub}_ses-{ses}_task-{cond}_eeg"
    with tempfile.TemporaryDirectory() as d:
        for ext in ("set", "fdt"):
            _dl(f"{B902}/{sub}/ses-{ses}/eeg/{stem}.{ext}", Path(d) / f"{stem}.{ext}")
        return ingest(Path(d) / f"{stem}.set")


def _pair(sub, kind, S, ka, kb, variant, i, j):
    from neurolens.outputs.phase4 import compare_series
    (sa, ia), (sb, ib) = S[ka], S[kb]
    row = {"sub": sub, "kind": kind, "variant": variant, "i": i, "j": j, "ia": ia, "ib": ib}
    if sa is not None and sb is not None:
        try:
            c = compare_series(sa, sb); row["cells"] = c["cells"]; row["warnings"] = c["warnings"]
        except Exception as exc:  # noqa: BLE001
            row["error"] = repr(exc)[:100]
    return row


def one148(sub):
    out = []
    try:
        S = {"full": {}, "s60": {}}
        for ses in (1, 2, 3):
            for tag, task in (("EC", "eyesclosed"), ("EO", "eyesopen")):
                try:
                    sig = load148(sub, ses, task)
                    S["full"][(tag, ses)] = series_of(sig, WIN_S)
                    S["s60"][(tag, ses)] = series_of(sig, 4.0, t_max=60.0, min_clean=12)
                except Exception as exc:  # noqa: BLE001
                    S["full"][(tag, ses)] = S["s60"][(tag, ses)] = (None, {"eligible": False, "why": "error:" + repr(exc)[:100]})
        for variant in ("full", "s60"):
            T = S[variant]
            for tag, kind in (("EC", "N_EC"), ("EO", "N_EO")):
                for i in (1, 2, 3):
                    for j in (1, 2, 3):
                        if i < j:
                            out.append(_pair(sub, kind, T, (tag, i), (tag, j), variant, i, j))
            for i in (1, 2, 3):
                out.append(_pair(sub, "C", T, ("EC", i), ("EO", i), variant, i, i))
    except Exception as exc:  # noqa: BLE001
        out.append({"sub": sub, "kind": "error", "error": repr(exc)[:150]})
    return out


def one902(sub):
    out = []
    try:
        S = {"full": {}, "s60": {}}
        for ses in (1, 2):
            for tag, cond in (("EC", "eyesclosed"), ("EO", "eyesopen")):
                try:
                    sig = load902(sub, ses, cond)
                    S["full"][(tag, ses)] = series_of(sig, WIN_S)
                    S["s60"][(tag, ses)] = series_of(sig, 4.0, t_max=60.0, min_clean=12)
                except Exception as exc:  # noqa: BLE001
                    S["full"][(tag, ses)] = S["s60"][(tag, ses)] = (None, {"eligible": False, "why": "error:" + repr(exc)[:100]})
        for variant in ("full", "s60"):
            out.append(_pair(sub, "C", S[variant], ("EC", 1), ("EO", 1), variant, 1, 1))      # NS session: primary B-H5
            out.append(_pair(sub, "C_SD", S[variant], ("EC", 2), ("EO", 2), variant, 2, 2))   # SD session: descriptive
    except Exception as exc:  # noqa: BLE001
        out.append({"sub": sub, "kind": "error", "error": repr(exc)[:150]})
    return out


def subnum(s):
    return int(str(s).split("-")[-1])


def _rows(rows, variant):
    return [dict(r, sub=subnum(r["sub"])) for r in rows if r.get("variant", "full") == variant]


def assess(rows148, rows902):
    res = {}
    for variant in ("full", "s60"):
        R = _rows(rows148, variant)
        block = {"primary" if variant == "full" else "descriptive": r111.main_hypotheses(R)}
        h4 = r111.h4(R, min_pairs=20)
        block["H4"] = h4
        by_pair = {}
        for r in R:
            if r["kind"] == "N_EC" and r.get("cells"):
                by_pair.setdefault(f"{r['i']}-{r['j']}", []).append(r111.pair_metrics(r["cells"], "N_EC")["up_all"])
        block["N_EC_up_all_by_session_pair"] = {k: round(float(np.mean(v)), 3) for k, v in by_pair.items()}
        res[f"A_{variant}"] = block
    for variant in ("full", "s60"):
        R = _rows(rows902, variant)
        hit = r111.by_participant(R, "C", "hit")
        entry = {"n_participants": len(hit)}
        if hit:
            m, ci = r111.boot_mean(hit.values())
            entry.update({"mean_hit_C_NS": round(m, 3), "ci95": ci, "ok": bool(m >= 0.80 and ci[0] >= 0.70)})
        hs = r111.by_participant(R, "C_SD", "hit")
        entry["mean_hit_C_SD"] = round(float(np.mean(list(hs.values()))), 3) if hs else None
        res[f"B_{variant}"] = entry
    a = res["A_full"]["primary"]
    ok = lambda k: a.get(k, {}).get("ok", False)  # noqa: E731
    b_ok = bool(res["B_full"].get("ok"))
    res["decision"] = ("reinstate_marker_for_long_records" if ok("H1") and ok("H2") and ok("H3") and b_ok
                       else "q95_corridor" if res["A_full"]["H4"]["q95_corridor_ok"]
                       else "marker_stays_withdrawn")
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("run148", "run902"):
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        out = Path(sys.argv[2])
        done = {json.loads(l)["sub"] for l in out.read_text().splitlines()} if out.exists() else set()
        if cmd == "run148":
            todo, fn = [s for s in range(1, 61) if s not in done], one148
        else:
            from run_sleepdep_prereg103 import participants
            todo, fn = [p["participant_id"] for p in participants() if p["participant_id"] not in done], one902
        with ProcessPoolExecutor(w) as ex, open(out, "a") as fh:
            for res in ex.map(fn, todo):
                for r in res:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
    else:
        a = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        b = [json.loads(l) for l in Path(sys.argv[3]).read_text().splitlines()]
        res = assess(a, b)
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
