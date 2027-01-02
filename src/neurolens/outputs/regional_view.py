"""Interactive regional view: diagnostic process and regional cortical map on one synchronised screen (increment 76).

Two linked layers: (1) the diagnostic timeline (detector events, sleep stages if available, artefacts, regional band-power
strips) and (2) a scalp map of the selected window (lobes x hemispheres, electrode interpolation) with hemispheric
asymmetry against normative limits. Scalp mapping from the 19 electrodes of the 10-20 system - **not** source
localisation, **not** a diagnosis, and it never states the side of a seizure focus (docs/increment75_report.md).
The output is one self-contained HTML file (no external libraries or network access).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import yaml

from ..contracts.events import event_channels
from ..layer3_features.regional import HOMOLOGOUS_PAIRS, REGIONS, canonical, regional_series

_ROOT = Path(__file__).resolve().parents[3]
CAVEAT = {
    "ru": "Скальповое картирование по электродам 10-20 (доли и полушария), не локализация источников и не диагноз. "
          "Сторона очага не определяется. Нормативный коридор асимметрии применим к записи целиком.",
    "uz": "10-20 elektrodlari bo‘yicha bosh terisi xaritasi (bo‘laklar va yarimsharlar), manba lokalizatsiyasi va tashxis emas. "
          "O‘choq tomoni aniqlanmaydi (75-bosqich). Assimetriya me’yor koridori butun yozuvga tegishli.",
}
EVENT_LABELS_RU = {
    "spike": "Спайк / острая волна", "ictal_ml": "Иктальный паттерн (ML)", "ictal": "Иктальный паттерн",
    "focal_slowing": "Фокальное замедление", "diffuse_slowing": "Диффузное замедление", "wicket": "Wicket-ритм",
    "burst_suppression": "Вспышка-подавление", "gped": "ГПД", "lpd": "ЛПД", "periodic": "Периодические разряды",
}


def _coords() -> dict[str, list[float]]:
    return {k: list(v) for k, v in yaml.safe_load((_ROOT / "configs/electrodes/coords_10_20.yaml").read_text())["positions"].items()
            if k in {c for r in REGIONS.values() for c in r}}


def load_norms() -> dict:
    return json.loads((_ROOT / "configs/regional_norms_v1.json").read_text())


def _good_windows(series: dict, channel: str) -> list[int]:
    """Windows that are not flagged as artefact and in which ``channel`` is good (increment 82)."""
    bad = set(series.get("bad_windows_by_channel", {}).get(channel, []))
    return [i for i, a in enumerate(series["artefact"]) if not a and i not in bad]


def _record_asymmetry(series: dict, norms: Mapping) -> dict:
    """Record-level AI = ln(mean P_right / mean P_left) over windows where both electrodes are good, with the normative flag."""
    names = series["channels"]
    out = {}
    car = series.get("reference") == "car"          # the normative corridor was fitted on common-average data only
    for left, right in HOMOLOGOUS_PAIRS:
        if left not in names or right not in names:
            continue
        ok = sorted(set(_good_windows(series, left)) & set(_good_windows(series, right)))
        if len(ok) < 3:
            continue
        pl = np.mean([10 ** series["log10_abs_alpha"][names.index(left)][i] for i in ok])
        pr = np.mean([10 ** series["log10_abs_alpha"][names.index(right)][i] for i in ok])
        ai = float(np.log(pr / pl))
        lo, hi = norms["limits"].get(f"{left}-{right}", [None, None]) if car else [None, None]
        flag = None if lo is None else ("right>left" if ai > hi else ("left>right" if ai < lo else None))
        out[f"{left}-{right}"] = {"ai": round(ai, 3), "low": lo, "high": hi, "flag": flag}
    return out


def _procedures(p: Mapping | None) -> dict | None:
    """Intervals and the clinician-facing results of the activation procedures (eyes, HV, photic) for the time axis."""
    if not p or "intervals_s" not in p:
        return None
    iv = {k: list((p["intervals_s"] or {}).get(k) or []) for k in ("eyes_closed", "eyes_open", "hv", "photic")}
    if not any(iv.values()) and not p.get("ec_pdr_hz"):
        return None
    hv = p.get("hv") or {}
    return {"intervals": iv, "ec_pdr_hz": p.get("ec_pdr_hz"), "reactive": p.get("reactive"), "alpha_attenuation": p.get("alpha_attenuation"),
            "hv": {k: hv.get(k) for k in ("start_s", "duration_s", "slow_ratio_end", "slowing", "persists")} if hv else None,
            "photic": [{k: x.get(k) for k in ("hz", "start_s", "duration_s", "snr", "driving")} for x in (p.get("photic") or [])]}


def _burden_trend(alarms: list[dict], duration_s: float, max_bins: int = 48) -> dict | None:
    """Seizure-type alarm coverage and alarm counts per time bin (for long recordings)."""
    if duration_s <= 0:
        return None
    nb = int(max(1, min(max_bins, np.ceil(duration_s / 60.0))))
    w = duration_s / nb
    cov = [0.0] * nb
    cnt = [0] * nb
    for a in alarms:
        i0 = min(nb - 1, int(a["t0"] // w))
        cnt[i0] += 1
        if a["type"] in ("seizure", "status_epilepticus"):
            for i in range(nb):
                lo, hi = i * w, (i + 1) * w
                cov[i] += max(0.0, min(hi, a["t1"]) - max(lo, a["t0"]))
    frac = [round(min(1.0, c / w), 3) for c in cov]
    peak = int(np.argmax(frac)) if any(frac) else None
    return {"bin_s": round(w, 1), "seizure_fraction": frac, "alarm_count": cnt,
            "peak_bin": peak, "peak_fraction": frac[peak] if peak is not None else 0.0}


def _monitor(m: Mapping | None, series: Mapping) -> dict | None:
    """Alarms and burden of a ``MonitorSummary`` (dict) placed on the page's time axis."""
    if not m or (not m.get("alarms") and not m.get("seizure_burden") and not m.get("probability")):
        return None
    pr = m.get("probability") or None
    prob = None
    if pr and pr.get("p_max"):
        prob = {"bin_s": float(pr["bin_s"]), "t0": float(pr.get("t0") or 0.0), "p_max": [round(float(v), 3) for v in pr["p_max"]][:720],
                "thr": float(pr["threshold"]), "min_epochs": int(pr["min_epochs"]), "smooth": int(pr.get("smooth_epochs") or 1),
                "n_epochs": int(pr.get("n_epochs") or 0), "detector": str(pr.get("detector", ""))}
    al = []
    for a in (m.get("alarms") or [])[:500]:
        msg = a.get("message") or {}
        al.append({"id": str(a.get("id", "")), "type": str(a.get("type", "")), "sev": str(a.get("severity", "")),
                   "t0": round(float(a["t_start"]), 1), "t1": round(float(a["t_end"]), 1), "conf": round(float(a.get("confidence") or 0), 2),
                   "channels": a.get("channels") or [], "where": _event_regions(a.get("channels") or []),
                   "ru": msg.get("ru", ""), "uz": msg.get("uz", ""), "critical": bool(a.get("is_critical_finding")),
                   "shift": _alarm_shift(series, float(a["t_start"]), float(a["t_end"])),
                   "pmax": _alarm_pmax(prob, float(a["t_start"]), float(a["t_end"]))})
    return {"alarms": al, "prob": prob, "trend": _burden_trend(al, float(series["duration_s"])), "burden": m.get("seizure_burden"), "per_hour": m.get("alarms_per_hour"),
            "budget": m.get("false_alarm_budget_per_hour"), "within_budget": m.get("within_budget"),
            "warnings": [str(w) for w in (m.get("warnings") or [])][:5]}


def _alarm_pmax(prob: Mapping | None, t0: float, t1: float) -> float | None:
    """Largest binned smoothed probability over the bins that overlap the alarm span (None without a probability trace)."""
    if not prob or not prob["p_max"]:
        return None
    b0, w = prob["t0"], prob["bin_s"]
    lo = max(0, int(np.floor((t0 - b0) / w)))
    hi = min(len(prob["p_max"]) - 1, int(np.floor((t1 - b0) / w)))
    if hi < lo:
        return None
    return round(float(max(prob["p_max"][lo:hi + 1])), 3)


def _alarm_shift(series: Mapping, t0: float, t1: float, base_windows: int = 6) -> list[dict]:
    """Descriptive: where does broadband log10 power rise in the alarm span vs. the preceding background?

    Per scalp cell (lobe x hemisphere): change of the band-mean log10 absolute power, alarm windows
    minus up to ``base_windows`` windows before (needs >= 2). A pointer for the reviewer, not source localisation.
    """
    ws = float(series["win_s"]); n = int(series["n_windows"])
    a = max(0, min(n - 1, int(t0 // ws))); b = max(a, min(n - 1, int(max(t0, t1 - 1e-6) // ws)))
    base = list(range(max(0, a - base_windows), a))
    if len(base) < 2:
        return []
    names = series["channels"]
    tot = np.mean([np.asarray(r, float) for r in series["log10_abs"].values()], axis=0)  # ch x win
    out = []
    for region, chans in REGIONS.items():
        for side in ("L", "R"):
            idx = [names.index(c) for c in chans if c in names and not c.endswith("z") and (int(c[-1]) % 2 == 1) == (side == "L")]
            if not idx:
                continue
            d = float(np.nanmean(tot[idx][:, a:b + 1]) - np.nanmean(tot[idx][:, base]))
            if np.isfinite(d):
                out.append({"region": region, "side": side, "d_log10": round(d, 3)})
    out.sort(key=lambda x: -x["d_log10"])
    return out[:3]


def _common_alpha(series: Mapping) -> dict | None:
    """Common alpha-power dynamics across the lobe x hemisphere cells (increments 98, 101): z-scored score of the first principal
    component per window (positive = alpha above the record's typical level in most areas), and its share of the variance.
    Not a diagnosis; shown only with >= 6 cells and >= 8 clean windows."""
    names = series["channels"]
    A = np.asarray(series["log10_abs"]["alpha"], float).copy()
    for ch, bad in (series.get("bad_windows_by_channel") or {}).items():
        if ch in names and bad:
            A[names.index(ch), list(bad)] = np.nan
    rows = []
    for region, chans in REGIONS.items():
        for odd in (1, 0):
            idx = [names.index(c) for c in chans if c in names and not c.endswith("z") and int(c[-1]) % 2 == odd]
            if idx:
                with np.errstate(all="ignore"):
                    rows.append(np.nanmean(A[idx], axis=0))
    if len(rows) < 6:
        return None
    X = np.array(rows)
    ok = np.array([not a for a in series["artefact"]]) & np.isfinite(X).all(axis=0)
    if ok.sum() < 8:
        return None
    Xo = X[:, ok]
    ev, vec = np.linalg.eigh(np.cov(Xo))
    v = vec[:, -1] * (1.0 if vec[:, -1].sum() >= 0 else -1.0)       # orientation: positive = alpha up in most cells
    score = v @ (Xo - Xo.mean(axis=1, keepdims=True))
    z = (score - score.mean()) / (score.std() + 1e-12)
    out = [None] * X.shape[1]
    for i, w in enumerate(np.flatnonzero(ok)):
        out[int(w)] = round(float(z[i]), 2)
    return {"share": round(float(ev[-1] / ev.sum()), 3), "z": out, "n_cells": len(rows)}


def _event_regions(channels: list[str]) -> list[dict]:
    out = []
    for c in (canonical(x) for x in channels):
        for region, chans in REGIONS.items():
            if c in chans:
                side = "mid" if c.endswith("z") else ("L" if int(c[-1]) % 2 else "R")
                out.append({"ch": c, "region": region, "side": side})
    return out


def _best_event_times(events: list[dict]) -> list[float]:
    """Start of the most confident event per (code, side) - the moments the case page links to."""
    best: dict[tuple, dict] = {}
    for e in events:
        k = (e["code"], tuple(sorted({w["side"] for w in e["where"]})))
        if k not in best or e["conf"] > best[k]["conf"]:
            best[k] = e
    return [e["t0"] for e in sorted(best.values(), key=lambda e: -e["conf"])]


def _told(report: Mapping, lang: str) -> list[str]:
    """The alarms and the reasons for a physician's look, as the protocol gives them (increment 221)."""
    out = [(c.get("text") or {}).get(lang) for c in report.get("critical_findings") or []] + [(report.get("escalation_reason") or {}).get(lang)]
    return [x for x in out if x]


def build_view(signal: np.ndarray, channels: list[str], fs: float, result_json: Mapping | None = None,
               win_s: float = 10.0, norms: Mapping | None = None, title: str = "", monitor: Mapping | None = None,
               age_years: float | None = None, pma_weeks: float | None = None, live: Mapping | None = None) -> dict:
    result_json = result_json or {}
    norms = norms or load_norms()
    series = regional_series(signal, channels, fs, win_s=win_s)
    labels = {}
    for n in (result_json.get("causal_graph") or {}).get("nodes", []):
        if n.get("event_code") and n.get("label_ru"):
            labels.setdefault(n["event_code"], n["label_ru"])
    events = []
    for e in (result_json.get("events") or [])[:3000]:
        events.append({"code": e["code"], "label": labels.get(e["code"], EVENT_LABELS_RU.get(e["code"], e["code"])),
                       "t0": round(float(e["t_start"]), 2), "t1": round(float(e["t_end"]), 2),
                       "conf": round(float(e.get("confidence") or 0), 2), "channels": event_channels(e), "silent": (e.get("metadata") or {}).get("silent_electrodes"),
                       "where": _event_regions(event_channels(e)),
                       **({"periodic_doubt": d} if (d := (e.get("metadata") or {}).get("periodic_doubt")) else {})})
    sleep = result_json.get("sleep_staging") or {}
    rep = result_json.get("report") or {}
    imp = (rep.get("impression") or {})
    view = {
        "version": "regional_view_v1", "title": title or "Региональная карта коры", "caveat": CAVEAT,
        "record": {"duration_s": series["duration_s"], "n_channels": len(series["channels"]), "win_s": series["win_s"],
                   "reference": series["reference"],
                   "impression_ru": imp.get("ru"), "impression_uz": imp.get("uz"), "told_ru": _told(rep, "ru"), "told_uz": _told(rep, "uz"),
                   "critical": [str(c.get("code", c)) if isinstance(c, dict) else str(c) for c in (result_json.get("critical_findings") or [])]},
        "series": series, "coords": _coords(), "regions": {k: list(v) for k, v in REGIONS.items()},
        "pairs": [f"{l}-{r}" for l, r in HOMOLOGOUS_PAIRS], "asymmetry_record": _record_asymmetry(series, norms),
        "norms": {"version": norms["version"], "fit": norms["fit"], "checked_on": norms["checked_on"]},
        "montage_check": result_json.get("montage_check"),
        "procedures": _procedures(result_json.get("procedures")),
        "events": events,
        "silent": (result_json.get("electrodes") or {}).get("silent") or [],
        "monitor": _monitor(monitor, series),
        "common_alpha": None if (isinstance(sleep, dict) and sleep.get("hypnogram")) else _common_alpha(series),
        "clinical": result_json.get("clinico_eeg"),
        "hypnogram": sleep.get("hypnogram") if isinstance(sleep, dict) else None,
    }
    try:  # increment 110 (phase 4): sleep panel and shift summary (descriptive)
        from .phase4 import shift_summary, sleep_panel

        view["sleep_panel"] = sleep_panel(series, view["hypnogram"])
        view["shift"] = None if view["hypnogram"] else shift_summary(series, view["monitor"])
    except Exception as exc:  # noqa: BLE001
        view["sleep_panel"], view["shift"], view["phase4_error"] = None, None, str(exc)
    try:  # increment 108: neutral "sharp change" indicator (pre-registered theta; labelled episodes are NOT enabled: D141)
        if abs(float(series["win_s"]) - 10.0) < 1e-9:
            from ..layer3_features.state_change import detect_state_changes, features_from_series

            F, art, _ = features_from_series(series)
            det = detect_state_changes(F, art, 1.0)
            view["change"] = {"theta": 1.0, "valid": det["valid"], "D": det["D"], "boundaries": [b["t"] for b in det["boundaries"]]} if det["valid"] else None
        else:
            view["change"] = None
    except Exception as exc:  # noqa: BLE001
        view["change"] = None
        view["change_error"] = str(exc)
    try:  # increment 107: raw traces around the cursor and spectrograms (measured views); never break the view
        from .dynamics import amplitude_lane, raw_segments, spectrogram_cells

        try:  # increment 138: amplitude lane; a failure leaves only this lane out
            view["amp"] = amplitude_lane(signal, channels, fs, series)
        except Exception as exc:  # noqa: BLE001
            view["amp"], view["amp_error"] = None, str(exc)
        try:  # increment 163: heart rate lane; a failure leaves only this lane out
            from ..layer3_features.heart_rate import MARKS, lane

            told = [a for a in (view["monitor"] or {}).get("alarms", []) if a["type"] in MARKS]
            true_times = (live or {}).get("alarms", {})       # increment 165: on the live page an alarm may begin before the buffer does
            view["heart"] = lane(signal, channels, fs, [(e["t0"], e["t1"], e["code"]) for e in events if e["code"] in MARKS],
                                 [true_times.get(a["id"], (a["t0"], a["t1"])) for a in told], None if not live or live["finished"] else signal.shape[1] / fs)
            for a, h in zip(told, (view["heart"] or {}).pop("alarms", [])):
                a["heart"] = (live or {}).get("heart", {}).get(a["id"]) or h      # a final answer outlives the buffer
        except Exception as exc:  # noqa: BLE001
            view["heart"], view["heart_error"] = None, str(exc)
        view["raw"] = raw_segments(signal, channels, fs, events, must=(live or {}).get("must") or _best_event_times(events))
        view["spec"] = spectrogram_cells(signal, channels, fs)
        try:  # increment 143: connectivity matrix; a failure leaves only this card out
            from .connectivity import cell_connectivity

            view["conn"] = cell_connectivity(signal, channels, fs)
        except Exception as exc:  # noqa: BLE001
            view["conn"], view["conn_error"] = None, str(exc)
        try:  # increment 144: recording-quality map; a failure leaves only this card out
            from .quality import quality_map

            view["qual"] = result_json.get("quality_map") or quality_map(signal, channels, fs)      # of the recording as it came, before the average reference
        except Exception as exc:  # noqa: BLE001
            view["qual"], view["qual_error"] = None, str(exc)
    except Exception as exc:  # noqa: BLE001
        view["raw"], view["spec"] = None, None
        view["dynamics_error"] = str(exc)
    try:  # increment 91: measured vs age/state expectation (atlas); never breaks the view
        from ..layer5_reasoning.atlas import check_record, expected_for

        states = {"wake_ec", "wake_eo", "drowsy", "n2", "n3", "rem", "sleep"} if view["hypnogram"] else {"wake_ec", "wake_eo", "drowsy"}
        view["regional_summary_cache"] = regional_summary(view)
        view["atlas"] = {"check": check_record(view, age_years, pma_weeks),
                         "expected": [{k: e.get(k) for k in ("id", "state", "region", "expect_ru", "pitfall_ru")}
                                      for e in expected_for(age_years, pma_weeks, states)],
                         "review_status": "unreviewed"}
        view.pop("regional_summary_cache")
        import yaml as _yaml  # teaching mode (increment 94): state-aware expectations + region cards, unreviewed
        cards = _yaml.safe_load((_ROOT / "configs/atlas/region_cards_v1.yaml").read_text(encoding="utf-8"))
        view["teaching"] = {"expected_all": [{k: e.get(k) for k in ("id", "state", "region", "expect_ru", "pitfall_ru")}
                                             for e in expected_for(age_years, pma_weeks, None)],
                            "cards": cards["regions"], "diffuse": cards["diffuse"], "review_status": "unreviewed",
                            "mechanisms": _yaml.safe_load((_ROOT / "configs/atlas/mechanism_cards_v1.yaml").read_text(encoding="utf-8"))["cards"]}
    except Exception as exc:  # noqa: BLE001
        view["atlas"] = {"error": str(exc)}
    return view


def render_html(view: Mapping) -> str:
    tpl = (Path(__file__).with_name("regional_view.html")).read_text(encoding="utf-8")
    data = json.dumps(view, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return tpl.replace("/*__DATA__*/null", data)


def write_regional_html(path: str | Path, signal: np.ndarray, channels: list[str], fs: float,
                        result_json: Mapping | None = None, **kw) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_html(build_view(signal, channels, fs, result_json, **kw)), encoding="utf-8")
    return p


def regional_summary(view: Mapping) -> dict:
    """Compact record-level summary for ``result_json['regional']`` (no time series)."""
    s = view["series"]
    names = s["channels"]
    bands = {}
    for b, rows in s["rel"].items():
        chm = {}
        for c in names:
            ok = _good_windows(s, c) or list(range(s["n_windows"]))
            chm[c] = float(np.mean([rows[names.index(c)][i] for i in ok]))
        bands[b] = {r: round(float(np.mean([chm[c] for c in chans if c in chm])), 4)
                    for r, chans in REGIONS.items() if any(c in chm for c in chans)}
    counts: dict[str, int] = {}
    for e in view["events"]:
        for w in e["where"]:
            key = f"{w['region']}_{w['side']}"
            counts[key] = counts.get(key, 0) + 1
    return {"version": view["version"], "level": "scalp regions from the available 10-20 electrodes; not source localisation",
            "reference": s["reference"], "n_electrodes": len(names), "window_s": s["win_s"], "n_windows": s["n_windows"], "artefact_window_fraction": round(float(np.mean(s["artefact"])), 3),
            "relative_power_by_region": bands, "asymmetry_alpha": view["asymmetry_record"], "norms": view["norms"]["version"],
            "events_by_region": counts, "montage_check": view.get("montage_check"), "events_without_channels": sum(1 for e in view["events"] if not e["where"]),
            "limitations": CAVEAT["ru"]}


def plot_regional_static(view: Mapping, out_path: str | Path) -> Path:
    """Static figure for the PDF: record-mean band maps, asymmetry with normative corridor, timeline with events."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .topomap import plot_topomap

    s = view["series"]
    names = s["channels"]
    coords = {k: tuple(v) for k, v in view["coords"].items()}
    fig = plt.figure(figsize=(11, 8.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.15, 1.0], hspace=0.45, wspace=0.15)
    for k, (b, ru) in enumerate((("delta", "дельта"), ("theta", "тета"), ("alpha", "альфа"), ("beta", "бета"))):
        ax = fig.add_subplot(gs[0, k])
        vals = {c: float(np.mean([s["rel"][b][names.index(c)][i] for i in (_good_windows(s, c) or range(s["n_windows"]))])) for c in names}
        plot_topomap(ax, vals, coords, title=f"{ru}, отн. мощность (вся запись)", cmap="viridis")
    # asymmetry
    ax = fig.add_subplot(gs[1, :])
    pairs = view["pairs"]
    for j, p in enumerate(pairs):
        rec = view["asymmetry_record"].get(p)
        if not rec:
            continue
        ax.barh(j, rec["high"] - rec["low"], left=rec["low"], color="#b9c8dc", height=0.6, zorder=1)
        ax.plot(rec["ai"], j, marker="D", color="#c2410c" if rec["flag"] else "#1b5fd1", zorder=3)
    ax.axvline(0, color="k", lw=0.8, alpha=0.5)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels(pairs, fontsize=8)
    ax.invert_yaxis()
    far = max([2.0] + [1.1 * abs(r[k]) for r in view["asymmetry_record"].values() if r for k in ("ai", "low", "high") if np.isfinite(r[k])])
    ax.set_xlim(-far, far)
    ax.set_xlabel("ln(P правое / P левое), альфа;  ← левое сильнее | правое сильнее →;  коридор — нормативные пределы здоровых", fontsize=8)
    ax.set_title("Межполушарная асимметрия альфа-ритма (вся запись; ромб — значение, полоса — норма 2.5–97.5%)", fontsize=9)
    # timeline: events + regional alpha strip
    ax = fig.add_subplot(gs[2, :])
    cells = [(r, side) for r in REGIONS for side in ("L", "R")]
    mat = []
    for r, side in cells:
        ch = [c for c in REGIONS[r] if c in names and (c.endswith("z") or (int(c[-1]) % 2 == (1 if side == "L" else 0)))]
        mat.append(np.mean([s["rel"]["alpha"][names.index(c)] for c in ch], axis=0) if ch else np.zeros(s["n_windows"]))
    ax.imshow(np.array(mat), aspect="auto", cmap="viridis", extent=[0, s["duration_s"], len(cells), 0], interpolation="nearest")
    ax.set_yticks(np.arange(len(cells)) + 0.5)
    ru = {"frontal": "лоб.", "central": "центр.", "temporal": "вис.", "parietal": "тем.", "occipital": "зат."}
    ax.set_yticklabels([f"{ru[r]} {sd}" for r, sd in cells], fontsize=7)
    for e in view["events"][:400]:
        ax.plot([e["t0"], e["t0"]], [-0.2, -0.9], color="#d1342f", lw=1.2, clip_on=False)
    for k, a in enumerate(s["artefact"]):
        if a:
            ax.axvspan(k * s["win_s"], (k + 1) * s["win_s"], color="grey", alpha=0.45, lw=0)
    ax.set_xlabel("время, с (красные метки сверху — события детекторов; серое — окна с артефактами)", fontsize=8)
    ax.set_title("Процесс по времени: относительная альфа по областям (строки: лобная…затылочная × левое/правое)", fontsize=9)
    fig.suptitle("Региональная карта коры (скальповая, 19 электродов; не диагноз, сторона очага не определяется)", fontsize=11)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_path
