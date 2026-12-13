"""Increment 125 (pre-registered: docs/preregistration_increment125.md): lateralised markers on Siena Scalp EEG (focal epilepsy, known side).

    PYTHONPATH=src:scripts python scripts/run_prereg125_siena.py run OUT.jsonl [--workers 3]
    PYTHONPATH=src:scripts python scripts/run_prereg125_siena.py assess OUT.jsonl RESULT.json
"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_prereg115_posterior_max as r115  # noqa: E402
import run_prereg120_anphy_sleep as r120  # noqa: E402
import run_prereg123_asymmetry as r123  # noqa: E402

BASE = "https://physionet.org/files/siena-scalp-eeg/1.0.0"
THETA_B = 0.561                      # asymmetry threshold of increment 124 (fixed there; not refitted)
LAT = {"PN00": "R", "PN01": "L", "PN03": "R", "PN05": "L", "PN06": "L", "PN07": "L", "PN09": "L", "PN11": "R", "PN12": "L", "PN13": "L", "PN14": "L", "PN16": "L", "PN17": "R",
       "PN10": "B"}
BASE_OFF, CTL_OFF, BLOCK = 1200, 1800, 60
STD = {n.upper(): n for n in ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz")}
DUR_MIN, DUR_MAX = 30, 600
MIN_CLEAN_I = 12                     # clean 4-s windows required in the ictal block (inc 126 lowers it)


def _t(s):
    m = re.search(r"(\d{1,2})[.:](\d{2})[.:](\d{2})", s)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else None


def parse_seizures(text):
    """-> [{file, onset_s, dur_s}] ; clock times, differences modulo 24 h; file-name typo PNO6 -> PN06.
    Amendment A1: also accepts the shorter layout ("Start time"/"End time", file name and registration times given once before the seizure blocks)."""
    parts = re.split(r"(?im)^\s*Seizure n", text)
    head, blocks = parts[0], parts[1:]
    g_f = re.search(r"File name:\s*(\S+)", head)
    g_rs = re.search(r"Registration start time:\s*([^\n]+)", head)
    out, seen = [], {}
    for blk in blocks:
        f = re.search(r"File name:\s*(\S+)", blk) or g_f
        rs = re.search(r"Registration start time:\s*([^\n]+)", blk) or g_rs or (seen.get(f.group(1)) if f else None)   # A1: later seizures of the same file may omit it
        if f and hasattr(rs, "group"):
            seen[f.group(1)] = rs
        ss = re.search(r"^\s*(?:Seizure\s+)?start time:\s*([^\n]+)", blk, re.I | re.M)
        se = re.search(r"^\s*(?:Seizure\s+)?end time:\s*([^\n]+)", blk, re.I | re.M)
        if not (f and rs and ss and se):
            continue
        t_rs, t_ss, t_se = _t(rs.group(1)), _t(ss.group(1)), _t(se.group(1))
        if None in (t_rs, t_ss, t_se):
            continue
        out.append({"file": re.sub(r"^PN[O0]", "PN0", f.group(1)), "onset_s": (t_ss - t_rs) % 86400, "dur_s": (t_se - t_ss) % 86400})
    return out


def plan(sz, n_rec):
    """-> blocks (start seconds) for one seizure or None: ictal I at onset, baseline B 1200 s before, control C 1800 s before; seizure duration 30..600 s."""
    if not (DUR_MIN <= sz["dur_s"] <= DUR_MAX):
        return None
    o = sz["onset_s"]
    if o - CTL_OFF < 0 or o + BLOCK > n_rec:
        return None
    return {"I": o, "B": o - BASE_OFF, "C": o - CTL_OFF}


def li(cells):
    """lateralisation index: mean over 5 regions x 4 bands of (d_L - d_R); > 0: larger rise on the left."""
    by = {(c["region"], c["side"], c["band"]): c["d_log10"] for c in cells}
    keys = [(g, b) for g in r123.REG for b in r123.BANDS]
    if any((g, "L", b) not in by or (g, "R", b) not in by for g, b in keys):
        return None
    return float(np.mean([by[(g, "L", b)] - by[(g, "R", b)] for g, b in keys]))


def std_names(labels):
    keep, names = [], []
    for i, l in enumerate(labels):
        n = re.sub(r"^EEG\s+", "", l.strip()).upper()
        if l.strip().upper().startswith("EEG") and n in STD:
            keep.append(i)
            names.append(STD[n])
    return keep, names


def get_header(url):
    ns = int(r120._curl(url, rng="252-255"))
    return r120.edf_header(r120._curl(url, rng=f"0-{256 + 256 * ns - 1}"))


def read_blocks(url, hdr, starts):
    """Range-read 60-s blocks of an uncompressed EDF -> {key: (names, x[ch, samples] in uV, fs)} (standard 10-20 EEG channels only)."""
    rs = 2 * sum(hdr["nsamp"])
    keep, names = std_names(hdr["labels"])
    edge = np.concatenate([[0], np.cumsum(hdr["nsamp"])])
    sc = (hdr["pmax"] - hdr["pmin"]) / (hdr["dmax"] - hdr["dmin"])
    out = {}
    for k, t in starts.items():
        raw = r120._curl(url, rng=f"{hdr['hdr_bytes'] + t * rs}-{hdr['hdr_bytes'] + (t + BLOCK) * rs - 1}")
        v = np.frombuffer(raw, dtype="<i2").reshape(BLOCK, -1).astype(np.float64)
        cols = [((v[:, edge[i]:edge[i + 1]] - hdr["dmin"][i]) * sc[i] + hdr["pmin"][i]).reshape(-1) for i in keep]
        out[k] = (names, np.stack(cols), hdr["nsamp"][keep[0]] / hdr["rec_dur"])
    return out


def one(pid):
    from run_prereg118_sedation import _pair
    row = {"patient": pid, "lat": LAT[pid], "pairs": []}
    try:
        txt = r120._curl(f"{BASE}/{pid}/Seizures-list-{pid}.txt").decode("utf-8", "replace")
        for si, sz in enumerate(parse_seizures(txt)):
            url, hdr, last = f"{BASE}/{pid}/{sz['file']}", None, None
            for cand in dict.fromkeys([sz["file"], sz["file"].replace(".edf", "-1.edf"), sz["file"].replace("-.edf", "-1.edf")]):   # A1: PN01.edf is stored as PN01-1.edf
                url = f"{BASE}/{pid}/{cand}"
                for _ in range(3):                                                         # A1: transient network errors
                    try:
                        hdr = get_header(url)
                        break
                    except Exception as exc:  # noqa: BLE001
                        last = exc
                if hdr is not None:
                    break
            if hdr is None:
                row["pairs"].append({"seizure": si, "error": "header: " + repr(last)[:80]})
                continue
            pl = plan(sz, hdr["n_rec"])
            if pl is None:
                row["pairs"].append({"seizure": si, "skipped": "no plan (duration or position)"})
                continue
            blocks = read_blocks(url, hdr, pl)
            ser = {k: r120.series_block(*v, min_clean=MIN_CLEAN_I if k == "I" else 12) for k, v in blocks.items()}
            for kind, a, b in (("SZ", "B", "I"), ("CTL", "C", "B")):
                p = _pair(0, kind, ser[a], ser[b], 0)
                row["pairs"].append({**p, "seizure": si, "kind": kind, "onset_s": sz["onset_s"], "dur_s": sz["dur_s"]})
    except Exception as exc:  # noqa: BLE001
        row["error"] = repr(exc)[:150]
    return row


def binom_p(k, n):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


def assess(rows):
    res = {"threshold": THETA_B}
    per = {"SZ": {}, "CTL": {}}
    for r in rows:
        for p in r.get("pairs", []):
            if p.get("cells") and p.get("kind") in per:
                a, l = r123.asym(p["cells"]), li(p["cells"])
                if a is not None and l is not None:
                    per[p["kind"]].setdefault(r["patient"], []).append((a, l))
    lat = {r["patient"]: r["lat"] for r in rows}
    uni = {p: v for p, v in per["SZ"].items() if lat.get(p) in ("L", "R")}
    flag = {p: float(np.mean([a >= THETA_B for a, _ in v])) for p, v in uni.items()}
    res["H2"] = r115.block(flag, "sens", 0.30, 0.50, 10)
    conc = {}
    for p, v in uni.items():
        s = [(l > 0) == (lat[p] == "L") for _, l in v]
        conc[p] = float(np.mean(s)) > 0.5 if len(s) != 2 or s[0] == s[1] else None   # ties (1 of 2) excluded
    ev = {p: c for p, c in conc.items() if c is not None}
    k, n = sum(ev.values()), len(ev)
    res["H1"] = {"n_patients": n, "concordant": k, "p_one_sided": round(binom_p(k, n), 4) if n else None, "evaluable": n >= 10, "ok": bool(n >= 10 and binom_p(k, n) < 0.05)}
    ctl = {p: float(np.mean([a >= THETA_B for a, _ in v])) for p, v in per["CTL"].items() if lat.get(p) in ("L", "R")}
    res["H3"] = r115.block(ctl, "coverage", 0.75, 0.90, 10)
    cc = {p: float(np.mean([(l > 0) == (lat[p] == "L") for _, l in v])) for p, v in per["CTL"].items() if lat.get(p) in ("L", "R")}
    flagged = [(l > 0) == (lat[p] == "L") for p, v in uni.items() for a, l in v if a >= THETA_B]
    bil = {p: [round(a, 3) for a, _ in v] for p, v in per["SZ"].items() if lat.get(p) == "B"}
    res["descriptive"] = {"H4_control_sign_concordance_mean": round(float(np.mean(list(cc.values()))), 3) if cc else None,
                          "H5_flagged_ictal_pairs_concordant": [int(sum(flagged)), len(flagged)],
                          "per_patient_SZ_asym_median": {p: round(float(np.median([a for a, _ in v])), 3) for p, v in sorted(per["SZ"].items())},
                          "per_patient_SZ_LI_median": {p: round(float(np.median([l for _, l in v])), 3) for p, v in sorted(per["SZ"].items())},
                          "bilateral_PN10_SZ_asym": bil,
                          "n_pairs": {k2: sum(len(v) for v in per[k2].values()) for k2 in per},
                          "unfit": sum(1 for r in rows for p in r.get("pairs", []) if p.get("kind") in per and not p.get("cells")),
                          "skipped": sum(1 for r in rows for p in r.get("pairs", []) if p.get("skipped") or p.get("error")),
                          "errors": sorted({str(r.get("error")) for r in rows if r.get("error")})[:3]}
    ok = lambda k2: res[k2].get("evaluable", False) and res[k2].get("ok", False)  # noqa: E731
    res["decision"] = ("sign_and_flag_confirmed" if ok("H1") and ok("H2") and ok("H3") else "sign_only" if ok("H1") else "flag_only" if ok("H2") and ok("H3") else "not_confirmed")
    return res


def main():
    if sys.argv[1] == "run":
        workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
        with ProcessPoolExecutor(workers) as ex, open(sys.argv[2], "w") as f:
            for row in ex.map(one, sorted(LAT)):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
    else:
        rows = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        res = assess(rows)
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
