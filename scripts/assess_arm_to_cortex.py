"""Increment 164: from the wrist to the cortex on open recordings (OpenNeuro ds004388, CC0), checked once (docs/preregistration_increment164.md).

    PYTHONPATH=src python scripts/assess_arm_to_cortex.py <first> <last> <out.json> [curves.npz]

Reads one run of each person from the network, piece by piece, and keeps only the averages: nothing is stored on disk.
"""
import json
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BASE = "https://s3.amazonaws.com/openneuro.org"
A_MS, B_MS, BLANK = -50.0, 100.0, (-1.5, 4.0)                  # epoch, stimulus artefact
SKIP = {"FT9", "FT10", "F9", "F10", "LM"}                      # low rows of the cap: not on the head maps of the program
CENTRE = ("C2", "C4", "C6", "CP2", "CP4", "CP6")             # over the right sensory gyrus: the left arm was stimulated


def get(key):
    return subprocess.run(["curl", "-sSfL", "--retry", "4", "--retry-all-errors", "--max-time", "60", f"{BASE}/{key}"], capture_output=True, check=True).stdout.decode()


def first_run(n):
    import urllib.parse as u

    found = re.findall(r"<Key>([^<]*task-median_run-\d+_eeg\.fdt)</Key>", get(f"?list-type=2&max-keys=1000&prefix={u.quote(f'ds004388/sub-{n:03d}/eeg/')}"))
    return sorted(found)[0]


def epochs(key):
    """(stimuli, channels, samples) in microvolts, names, times."""
    names = [r.split("\t")[0] for r in get(key.replace("_eeg.fdt", "_channels.tsv")).splitlines()[1:] if r.strip()]
    ev = [int(float(r.split("\t")[4])) for r in get(key.replace("_eeg.fdt", "_events.tsv")).splitlines()[1:] if "Median" in r]
    fs = json.loads(get(key.replace("_eeg.fdt", "_eeg.json")))["SamplingFrequency"]
    a, b, c = int(A_MS * fs / 1000), int(B_MS * fs / 1000), len(names)
    p = subprocess.Popen(["curl", "-sSfL", "--max-time", "400", f"{BASE}/{key}"], stdout=subprocess.PIPE, bufsize=1 << 22)
    size, at, tail, out, k = 40000, 0, np.zeros((0, c), np.float32), [], 0
    while True:
        raw = p.stdout.read(size * c * 4)
        x = np.concatenate([tail, np.frombuffer(raw[: len(raw) // (4 * c) * 4 * c], "<f4").reshape(-1, c)])
        while k < len(ev) and ev[k] + b <= at + len(x):
            if ev[k] + a >= at:
                out.append(x[ev[k] + a - at: ev[k] + b - at].T.copy())
            k += 1
        keep = min(len(x), b - a)
        at, tail = at + len(x) - keep, x[len(x) - keep:]
        if len(raw) < size * c * 4:
            break
    if p.wait() != 0:
        raise OSError("the recording was not read to the end")
    return np.stack(out), names, np.arange(a, b) * 1000 / fs, fs


def local_current(v, names):
    """Voltage of every electrode freed from what its neighbours share with it (spherical splines, standard positions)."""
    import mne

    ev = mne.EvokedArray(v * 1e-6, mne.create_info(list(names), 1e4, "eeg"), verbose=False)
    ev.set_montage("standard_1005", match_case=False, verbose=False)
    return mne.preprocessing.compute_current_source_density(ev, verbose=False).data * 1e3


def person(n):
    from neurolens.layer3_features.evoked import clean, twice

    try:
        x, names, t, fs = epochs(first_run(n))
        i = {c: k for k, c in enumerate(names)}
        eeg = [c for c in names[: names.index("S35")] if c not in SKIP and c != "Fz-TH6"]
        m = (t > BLANK[0]) & (t < BLANK[1])
        l, r = np.flatnonzero(m)[[0, -1]]
        w = (t[m] - t[l - 1]) / (t[r + 1] - t[l - 1])
        x[:, :, m] = x[:, :, [l - 1]] * (1 - w).astype(np.float32) + x[:, :, [r + 1]] * w.astype(np.float32)
        x -= x[:, :, (t > -40) & (t < -5)].mean(2, keepdims=True)
        arm, neck = x[:, i["EP"]], x[:, i["SC6"]] - x[:, i["AC"]]
        head = x[:, [i[c] for c in eeg]]
        spread = np.median(np.abs(head - np.median(head, 0)), (0, 2))
        live = (spread > .1 * np.median(spread)) & (spread < 5 * np.median(spread))          # electrodes with no contact are left out
        head, eeg = head[:, live], [c for c, k in zip(eeg, live) if k]
        head = head - head.mean(1, keepdims=True)

        def halves(e, low, high):
            size = np.ptp(e, axis=-1)
            e = e[size <= 3 * np.median(size)] if e.ndim == 2 else e[(np.median(size, 1) <= 3 * np.median(size))]
            h = np.stack([e[::2].mean(0), e[1::2].mean(0)])
            return clean(e.mean(0), fs, low, high), clean(h, fs, low, high)

        res = {"person": n, "stimuli": len(x), "electrodes": len(eeg)}
        a_avg, a_h = halves(arm, 30, 2000)
        n_avg, n_h = halves(neck, 30, 500)
        res["N9"], res["N13"] = twice(a_avg, a_h, t, 7.5, 13), twice(n_avg, n_h, t, 10.5, 17)
        h_avg, h_h = halves(head, 30, 500)
        j = {c: k for k, c in enumerate(eeg)}
        pick = [c for c in ("CP4", "C4", "CP6") if c in j]
        side = {c: twice(h_avg[j[c]], h_h[:, j[c]], t, 16, 24) for c in pick}
        best = max(pick, key=lambda c: side[c]["size"] or 0)
        res["N20"] = {**side[best], "electrode": best}
        # the place is looked for on the whole head and over the whole window: the side is not hinted
        win = (t >= 16) & (t <= 24)
        for key, v in (("place", h_avg), ("place_half1", h_h[0]), ("place_half2", h_h[1])):
            c = local_current(v[:, win], eeg)
            e, k = np.unravel_index(int(np.argmin(c)), c.shape)
            res[key] = eeg[e]
            if key == "place":
                res["place_ms"], res["map"] = round(float(t[win][k]), 1), {n: round(float(q), 3) for n, q in zip(eeg, c[:, k])}
        keep = (t >= -5) & (t <= 45)
        return res, {"t": t[keep], "arm": a_avg[keep], "neck": n_avg[keep], "cortex": h_avg[j[best]][keep], "other": h_avg[j.get("CP3", j["C3"])][keep]}
    except Exception as exc:  # noqa: BLE001 - listed in the result
        return {"person": n, "error": f"{type(exc).__name__}: {exc}"}, None


def summary(rows, arm_cm):
    from assess_heart_rate import share
    from scipy.stats import binomtest, spearmanr

    ok = [r for r in rows if "error" not in r]
    peaks = ("N9", "N13", "N20")
    whole = [r for r in ok if all(r[p]["trusted"] for p in peaks)]
    of = lambda r, f: share([(q["person"], f(q)) for q in r])  # noqa: E731
    out = {"people": len(rows), "errors": [r for r in rows if "error" in r], "trusted": {p: of(ok, lambda q, p=p: q[p]["trusted"]) for p in peaks},
           "A1_all_three": of(ok, lambda q: all(q[p]["trusted"] for p in peaks)), "A2_order": of(whole, lambda q: q["N9"]["ms"] < q["N13"]["ms"] < q["N20"]["ms"]),
           "A3_place": of(ok, lambda q: q["place"] in CENTRE), "right_side": of(ok, lambda q: q["place"][-1] in "2468" or q["place"][-2:] == "10"),
           "A3_halves_agree": of(ok, lambda q: q["place_half1"] in CENTRE and q["place_half2"] in CENTRE)}
    out["A3_p_against_chance"] = float(binomtest(out["A3_place"]["yes"], len(ok), len(CENTRE) / 59, alternative="greater").pvalue)
    for p in peaks:
        g = [(arm_cm[r["person"]], r[p]["ms"]) for r in ok if r[p]["trusted"] and arm_cm.get(r["person"])]
        v = np.array([r[p]["ms"] for r in ok if r[p]["trusted"]])
        rho = spearmanr(*zip(*g), alternative="greater") if len(g) > 4 else None
        out[p] = {"mean": round(float(v.mean()), 2), "sd": round(float(v.std(ddof=1)), 2), "min": float(v.min()), "max": float(v.max()),
                  "arm_length": None if rho is None else {"n": len(g), "rho": round(float(rho.statistic), 2), "p": float(rho.pvalue)}}
    d = np.array([r["N20"]["ms"] - r["N13"]["ms"] for r in whole])
    out["N13_N20"] = {"mean": round(float(d.mean()), 2), "sd": round(float(d.std(ddof=1)), 2)}
    return out


def main(argv):
    with Pool(3) as pool:
        got = pool.map(person, range(int(argv[0]), int(argv[1]) + 1), chunksize=1)
    arm = {}
    for r in get("ds004388/participants.tsv").splitlines()[1:]:
        q = r.split("\t")
        arm[int(q[0][4:])] = float(q[6]) if re.fullmatch(r"[\d.]+", q[6]) else None
    total = summary([g[0] for g in got], arm)
    Path(argv[2]).write_text(json.dumps({**total, "rows": [g[0] for g in got]}, ensure_ascii=False, indent=1), encoding="utf-8")
    if len(argv) > 3:
        np.savez_compressed(argv[3], **{f"p{r['person']}_{k}": v for r, c in got if c for k, v in c.items()})
    print(json.dumps(total, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
