"""Visualisation phase 4 (increment 110): sleep panel, shift summary (ICU), visit comparison.

All three are DESCRIPTIVE: numbers computed from the regional series (lobe x hemisphere cells of the 10-20 electrodes), with
no new accuracy claim.  Absolute log10 power is used (relative power is invalid in sleep: D119/D120).  Nothing here localises a
source, states a focus side, or diagnoses (docs/visualization_dynamics_plan_2026-12-02.md, phase 4).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np

from ..layer3_features.regional import REGIONS

BANDS = ("delta", "theta", "alpha", "beta", "sigma")
STAGES = ("W", "N1", "N2", "N3", "REM")
EPOCH_S = 30.0
MIN_WINDOWS = 6          # minimum good windows on each side of a comparison / per stage
FLOOR_FACTOR = 2.0       # |d| is marked "above drift" when larger than FLOOR_FACTOR x within-session drift (descriptive, not validated)


def cells(channels: Sequence[str]) -> list[dict]:
    """Lobe x hemisphere cells present in ``channels`` (midline electrodes count for both sides, like the page)."""
    out = []
    for region, chans in REGIONS.items():
        for side in ("L", "R"):
            idx = [i for i, c in enumerate(channels) if c in chans and (c.endswith("z") or (int(c[-1]) % 2 == 1) == (side == "L"))]
            if idx:
                out.append({"region": region, "side": side, "idx": idx})
    return out


def _cell_series(series: Mapping, band: str) -> tuple[list[dict], np.ndarray]:
    """(cells, array cells x windows) of mean log10 absolute power in ``band``; artefact windows and bad channels -> NaN."""
    names = list(series["channels"])
    cs = cells(names)
    arr = np.asarray(series["log10_abs"][band], float)  # ch x win
    n = arr.shape[1]
    art = np.asarray(series["artefact"], bool)
    bad = series.get("bad_windows_by_channel", {})
    out = np.full((len(cs), n), np.nan)
    for k, c in enumerate(cs):
        vals = arr[c["idx"]].copy()
        for j, i in enumerate(c["idx"]):
            vals[j, [w for w in bad.get(names[i], []) if w < n]] = np.nan
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[k] = np.nanmean(vals, axis=0) if vals.size else np.nan
        out[k, art] = np.nan
    return cs, out


def _mean(x: np.ndarray) -> float | None:
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else None


def _r(v: float | None, k: int = 3) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), k)


def sleep_panel(series: Mapping, hypnogram: Sequence[str] | None) -> dict | None:
    """Sleep architecture from the hypnogram plus regional absolute power per stage (frontal delta, central sigma, occipital alpha).

    Architecture (descriptive): time per stage, total sleep time (TST = non-wake epochs), sleep onset latency (first non-W epoch),
    latency to N2, sleep efficiency over the hypnogram length, REM latency.  The hypnogram is whatever the user supplied
    (manual or automatic); the panel does not check it.
    """
    if not hypnogram:
        return None
    hyp = [str(s) for s in hypnogram]
    n_ep = len(hyp)
    cnt = {s: sum(1 for h in hyp if h == s) for s in STAGES}
    tst = n_ep - cnt["W"]

    def first(pred):
        for i, h in enumerate(hyp):
            if pred(h):
                return round(i * EPOCH_S / 60.0, 1)
        return None

    arch = {"n_epochs": n_ep, "minutes": {s: round(cnt[s] * EPOCH_S / 60.0, 1) for s in STAGES},
            "percent_tst": {s: (round(100.0 * cnt[s] / tst, 1) if tst and s != "W" else None) for s in STAGES},
            "tst_min": round(tst * EPOCH_S / 60.0, 1), "sleep_efficiency_percent": round(100.0 * tst / n_ep, 1),
            "sol_min": first(lambda h: h != "W"), "n2_latency_min": first(lambda h: h == "N2"), "rem_latency_min": first(lambda h: h == "REM")}
    ws = float(series["win_s"]); nw = int(series["n_windows"])
    stage_of = []
    for w in range(nw):
        c = (w + 0.5) * ws
        stage_of.append(hyp[min(n_ep - 1, int(c // EPOCH_S))] if c < n_ep * EPOCH_S else None)
    stage_of = np.array(stage_of, dtype=object)
    want = {"delta": ("frontal", "delta"), "sigma": ("central", "sigma"), "alpha": ("occipital", "alpha")}
    per_stage: dict[str, dict] = {s: {"n_windows": int(np.sum(stage_of == s))} for s in STAGES}
    for key, (region, band) in want.items():
        if band not in series["log10_abs"]:
            continue
        cs, arr = _cell_series(series, band)
        rows = [k for k, c in enumerate(cs) if c["region"] == region]
        if not rows:
            continue
        with np.errstate(all="ignore"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                reg = np.nanmean(arr[rows], axis=0)
        for s in STAGES:
            m = reg[stage_of == s]
            good = int(np.isfinite(m).sum())
            per_stage[s][f"{region}_{band}_log10"] = _r(_mean(m)) if good >= MIN_WINDOWS else None
    return {"architecture": arch, "per_stage": per_stage, "min_windows": MIN_WINDOWS,
            "note": "descriptive; hypnogram taken as given; absolute log10 power (relative power is invalid in sleep, D119/D120); no new accuracy claim"}


def shift_summary(series: Mapping, monitor: Mapping | None = None, span_s: float = 3600.0) -> dict | None:
    """What changed in the last ``span_s`` seconds vs the preceding span of the same length (ICU shift view).

    Per cell and band: change of mean log10 absolute power.  Alarms: counts and seizure-type coverage in each span.  Needs at least
    ``MIN_WINDOWS`` good windows in each span; otherwise the span is shortened to half of the record, and below that nothing is reported.
    Descriptive trend; not an alarm and not a replacement for one.
    """
    dur = float(series["duration_s"]); ws = float(series["win_s"]); nw = int(series["n_windows"])
    span = min(float(span_s), dur / 2.0)
    k = int(span // ws)
    if k < MIN_WINDOWS:
        return None
    last = slice(nw - k, nw); prev = slice(nw - 2 * k, nw - k)
    out_cells = []
    for band in ("delta", "theta", "alpha", "beta"):
        if band not in series["log10_abs"]:
            continue
        cs, arr = _cell_series(series, band)
        for c, row in zip(cs, arr):
            a, b = row[prev], row[last]
            if np.isfinite(a).sum() < MIN_WINDOWS or np.isfinite(b).sum() < MIN_WINDOWS:
                continue
            out_cells.append({"region": c["region"], "side": c["side"], "band": band, "prev": _r(_mean(a)), "last": _r(_mean(b)),
                              "d_log10": _r(_mean(b) - _mean(a))})
    t_last0 = (nw - k) * ws; t_prev0 = (nw - 2 * k) * ws
    al = {"prev": None, "last": None}
    if monitor and monitor.get("alarms") is not None:
        def span_stats(t0, t1):
            sel = [a for a in monitor["alarms"] if t0 <= a["t0"] < t1]
            seiz = sum(max(0.0, min(t1, a["t1"]) - max(t0, a["t0"])) for a in monitor["alarms"] if a["type"] in ("seizure", "status_epilepticus"))
            return {"alarms": len(sel), "critical": sum(1 for a in sel if a.get("critical")), "seizure_fraction": _r(seiz / (t1 - t0))}
        al = {"prev": span_stats(t_prev0, t_last0), "last": span_stats(t_last0, dur)}
    biggest = sorted(out_cells, key=lambda c: -abs(c["d_log10"] or 0))[:3]
    return {"span_s": k * ws, "t_prev0": t_prev0, "t_last0": t_last0, "cells": out_cells, "alarms": al, "biggest": biggest,
            "note": "descriptive trend: last span vs the preceding span; not an alarm; no clinical threshold exists"}


def compare_series(a: Mapping, b: Mapping, labels: tuple[str, str] = ("A", "B")) -> dict:
    """Visit comparison: per cell and band, mean log10 absolute power of B minus A over good windows.

    Reference for "is this difference more than the usual drift": within-session drift = |mean(first half) - mean(second half)| in each
    recording; a cell is marked ``above_drift`` when |d| exceeds ``FLOOR_FACTOR`` times the larger of the two drifts.  The factor is a
    descriptive convention, NOT validated (no pre-registered test); there is no clinical threshold.  Differences of montage, reference
    or recording state invalidate the comparison - they are reported as warnings.
    """
    warn = []
    ca, cb = list(a["channels"]), list(b["channels"])
    common = [c for c in ca if c in cb]
    if len(common) < 3:
        raise ValueError("fewer than 3 shared electrodes")
    if set(ca) != set(cb):
        warn.append("monta_differs")
    if a.get("reference") != b.get("reference"):
        warn.append("reference_differs")
    if abs(float(a["win_s"]) - float(b["win_s"])) > 1e-9:
        warn.append("window_differs")
    if min(float(a["duration_s"]), float(b["duration_s"])) < 120:
        warn.append("short_record")
    warn.append("state_not_checked")   # the page cannot tell whether both records are in the same state (eyes, sleep, drugs)
    # restrict both to common electrodes
    def sub(s):
        names = list(s["channels"]); idx = [names.index(c) for c in common]
        return {"channels": common, "win_s": s["win_s"], "n_windows": s["n_windows"], "artefact": s["artefact"],
                "bad_windows_by_channel": {c: v for c, v in (s.get("bad_windows_by_channel") or {}).items() if c in common},
                "log10_abs": {bd: np.asarray(v, float)[idx] for bd, v in s["log10_abs"].items()}}
    sa, sb = sub(a), sub(b)
    out = []
    for band in BANDS:
        if band not in sa["log10_abs"] or band not in sb["log10_abs"]:
            continue
        cs, xa = _cell_series(sa, band); _, xb = _cell_series(sb, band)
        for c, ra, rb in zip(cs, xa, xb):
            ga, gb = ra[np.isfinite(ra)], rb[np.isfinite(rb)]
            if ga.size < MIN_WINDOWS or gb.size < MIN_WINDOWS:
                continue
            drift = max(abs(ga[: ga.size // 2].mean() - ga[ga.size // 2:].mean()), abs(gb[: gb.size // 2].mean() - gb[gb.size // 2:].mean()))
            d = float(gb.mean() - ga.mean())
            out.append({"region": c["region"], "side": c["side"], "band": band, "a": _r(float(ga.mean())), "b": _r(float(gb.mean())),
                        "d_log10": _r(d), "drift": _r(float(drift)), "above_drift": bool(abs(d) > FLOOR_FACTOR * drift),
                        "n_a": int(ga.size), "n_b": int(gb.size)})
    return {"labels": list(labels), "shared_channels": common, "win_s": float(a["win_s"]),
            "duration_s": [float(a["duration_s"]), float(b["duration_s"])], "warnings": warn, "cells": out, "floor_factor": FLOOR_FACTOR, "min_windows": MIN_WINDOWS,
            "note": "descriptive; difference in log10 absolute power; the drift criterion is a convention, not validated; not a diagnosis"}
