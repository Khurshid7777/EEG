"""Input-quality panel for a stream of recordings (silent pilot or routine use): per-record quality flags and batch drift.

    python scripts/quality_panel.py RESULTS_DIR OUT.html [--json OUT.json] [--last 20]

Reads ``result.json`` files (``neurolens analyze --out``).  Rules are conventions, not clinical thresholds (shown on the page):
  short (< 120 s), few_channels (< 8 standard channels in the regional view), artefact_heavy (> 50 % artefact windows), poor_contact (min channel SQI < 0.5),
  montage_suspect (montage check), low_fs (< 200 Hz).  Batch drift: median of the last N records vs the earlier ones for artefact fraction and robust amplitude
  (robust shift = difference of medians / (1.4826 * MAD of earlier records); flagged at >= 2 with >= 30 records).  Aggregates only; no names, no signal.
"""
import html
import json
import statistics as st
import sys
from pathlib import Path

RULES = {"short": 120.0, "few_channels": 8, "artefact_heavy": 0.5, "poor_contact": 0.5, "low_fs": 200.0}
BAD = {"montage_suspect", "few_channels"}


def row(rid, res):
    rec = res.get("recording") or {}
    reg = res.get("regional") or {}
    sqi = (rec.get("quality") or {}).get("per_channel_sqi") or []
    af = reg.get("artefact_window_fraction")
    d = {"id": rid, "duration_s": rec.get("duration_s"), "fs": rec.get("sampling_rate_hz"), "n_channels": len(rec.get("channel_names") or []),
         "n_regional": reg.get("n_electrodes"), "artefact_fraction": af, "sqi_min": round(min(sqi), 3) if sqi else None,
         "amp_uv": (res.get("record_summary") or {}).get("robust_amplitude_uv"), "montage_suspect": (res.get("montage_check") or {}).get("suspect")}
    f = []
    if d["duration_s"] is not None and d["duration_s"] < RULES["short"]:
        f.append("short")
    if d["n_regional"] is not None and d["n_regional"] < RULES["few_channels"]:
        f.append("few_channels")
    if af is not None and af > RULES["artefact_heavy"]:
        f.append("artefact_heavy")
    if d["sqi_min"] is not None and d["sqi_min"] < RULES["poor_contact"]:
        f.append("poor_contact")
    if d["montage_suspect"]:
        f.append("montage_suspect")
    if d["fs"] is not None and d["fs"] < RULES["low_fs"]:
        f.append("low_fs")
    d["flags"], d["status"] = f, ("bad" if set(f) & BAD else "warn" if f else "ok")
    return d


def drift(vals, last):
    v = [x for x in vals if x is not None]
    if len(v) < 30 or last >= len(v) - 10:
        return {"evaluable": False, "n": len(v)}
    base, rec = v[:-last], v[-last:]
    mad = st.median(abs(x - st.median(base)) for x in base) * 1.4826
    sh = (st.median(rec) - st.median(base)) / mad if mad > 0 else None
    return {"evaluable": True, "n": len(v), "base_median": round(st.median(base), 3), "recent_median": round(st.median(rec), 3), "robust_shift": round(sh, 2) if sh is not None else None,
            "flag": bool(sh is not None and abs(sh) >= 2)}


def build(results, last=20):
    rows = [row(k, v) for k, v in results.items() if v]
    n = len(rows)
    share = {k: round(sum(k in r["flags"] for r in rows) / n, 3) if n else None for k in list(RULES) + ["montage_suspect"]}
    return {"n": n, "unreadable": [k for k, v in results.items() if not v], "status_counts": {s: sum(r["status"] == s for r in rows) for s in ("ok", "warn", "bad")},
            "flag_share": share, "drift": {"artefact_fraction": drift([r["artefact_fraction"] for r in rows], last), "amp_uv": drift([r["amp_uv"] for r in rows], last)},
            "rows": rows, "rules": RULES, "last": last}


def render(o):
    e = html.escape
    col = {"ok": "#2e7d32", "warn": "#b26a00", "bad": "#c62828"}
    tr = "".join(f"<tr><td>{e(str(r['id']))}</td><td style='color:{col[r['status']]}'>{r['status']}</td><td>{r['duration_s']}</td><td>{r['n_regional']}</td><td>{r['artefact_fraction']}</td><td>{r['sqi_min']}</td><td>{e(', '.join(r['flags']))}</td></tr>" for r in o["rows"])
    dr = "".join(f"<li>{k}: " + (f"последние {o['last']} vs ранее: {v['recent_median']} vs {v['base_median']}, сдвиг {v['robust_shift']}{' — <b>флаг</b>' if v['flag'] else ''}" if v["evaluable"] else f"мало записей ({v['n']} < 30)") + "</li>" for k, v in o["drift"].items())
    sh = ", ".join(f"{k}: {v}" for k, v in o["flag_share"].items())
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Панель качества входа</title>
<style>:root{{--bg:#fff;--fg:#1b1f24;--line:#d0d7de}}@media(prefers-color-scheme:dark){{:root{{--bg:#0d1117;--fg:#e6edf3;--line:#30363d}}}}body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:0 auto;max-width:980px;padding:16px}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid var(--line);padding:3px 8px;text-align:left}}.note{{opacity:.7;font-size:12px}}</style></head><body>
<h1>Панель качества входа / Kirish sifati paneli</h1>
<p>Записей: {o['n']}; не читаются: {len(o['unreadable'])}; ok {o['status_counts']['ok']} · предупреждения {o['status_counts']['warn']} · плохие {o['status_counts']['bad']}.</p>
<p>Доля записей с флагом — {e(sh)}.</p><h2>Дрейф входа</h2><ul>{dr}</ul>
<table><tr><th>id</th><th>статус</th><th>длительность, с</th><th>электродов (регион.)</th><th>доля артефактных окон</th><th>мин. SQI</th><th>флаги</th></tr>{tr}</table>
<p class="note">Правила — соглашения, не клинические пороги: короткая &lt; {RULES['short']} с; мало каналов &lt; {RULES['few_channels']}; артефактных окон &gt; {RULES['artefact_heavy']}; плохой контакт: мин. SQI &lt; {RULES['poor_contact']}; fs &lt; {RULES['low_fs']} Гц. Дрейф: сдвиг медианы последних записей относительно прежних в единицах робастного разброса (флаг при ≥ 2 и ≥ 30 записей). Только агрегаты и идентификаторы записей. Не оценка пациента.</p></body></html>"""


def main(argv):
    from pilot_collect import load_results
    last = int(argv[argv.index("--last") + 1]) if "--last" in argv else 20
    o = build(load_results(argv[1]), last)
    Path(argv[2]).write_text(render(o), encoding="utf-8")
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: o[k] for k in ("n", "status_counts", "flag_share", "drift")}, ensure_ascii=False))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main(sys.argv)
