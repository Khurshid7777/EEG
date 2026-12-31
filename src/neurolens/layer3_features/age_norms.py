"""How far the shares of the rhythms in each region are from healthy adults of the same age (increment 208).

Works on ``regional_series`` (what the regional page already shows). Scalp view, not source localisation; a deviation is not a
diagnosis. Whether the norm may be shown to a physician is decided by docs/preregistration_increment208.md."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

BANDS = ("delta", "theta", "alpha", "beta")
CELLS = {"frontal|L": ("Fp1", "F3", "F7"), "frontal|R": ("Fp2", "F4", "F8"), "central|L": ("C3",), "central|R": ("C4",), "temporal|L": ("T3", "T5"),
         "temporal|R": ("T4", "T6"), "parietal|L": ("P3",), "parietal|R": ("P4",), "occipital|L": ("O1",), "occipital|R": ("O2",)}
MIN_WINDOWS = 12            # of 10 s: two minutes
WIDTH_YEARS = 8.0
MIN_WEIGHT = 40.0           # fewer healthy people than this around the age: no answer
LIMIT = 1.96


def cell_values(series: Mapping) -> dict[str, float]:
    """{"occipital|L|alpha": logit of the mean share}; clean windows only."""
    names, art, bad = list(series["channels"]), np.asarray(series["artefact"], bool), series.get("bad_windows_by_channel") or {}
    out: dict[str, float] = {}
    for cell, chans in CELLS.items():
        got: dict[str, list[float]] = {b: [] for b in BANDS}
        for c in chans:
            if c not in names:
                continue
            ok = ~art
            ok[list(bad.get(c, []))] = False
            if ok.sum() < MIN_WINDOWS:
                continue
            for b in BANDS:
                got[b].append(float(np.asarray(series["rel"][b][names.index(c)])[ok].mean()))
        for b, v in got.items():
            if v:
                p = min(max(float(np.mean(v)), 1e-4), 1 - 1e-4)
                out[f"{cell}|{b}"] = float(np.log(p / (1 - p)))
    return out


def fit(ages: Sequence[float], rows: Sequence[Mapping[str, float]], width: float = WIDTH_YEARS) -> dict:
    """Weighted mean and spread for every year of age."""
    ages = np.asarray(ages, float)
    grid = np.arange(int(np.ceil(ages.min())), int(np.floor(ages.max())) + 1)
    w = np.exp(-.5 * ((grid[:, None] - ages[None, :]) / width) ** 2)
    norm = {}
    for k in sorted({k for r in rows for k in r}):
        x = np.array([r.get(k, np.nan) for r in rows], float)
        ok = np.isfinite(x)
        wk = w[:, ok]
        n = wk.sum(1)
        m = (wk * x[ok]).sum(1) / n
        s = np.sqrt((wk * (x[ok][None, :] - m[:, None]) ** 2).sum(1) / n)
        norm[k] = {"mean": m.round(4).tolist(), "sd": s.round(4).tolist(), "n": n.round(1).tolist()}
    return {"first_age": int(grid[0]), "width_years": width, "people": len(rows), "norm": norm}


def zscores(model: Mapping, age: float, values: Mapping[str, float]) -> dict[str, float]:
    i = int(round(age)) - model["first_age"]
    out = {}
    for k, v in values.items():
        n = model["norm"].get(k)
        if n and 0 <= i < len(n["mean"]) and n["n"][i] >= MIN_WEIGHT and n["sd"][i] > 0:
            out[k] = (v - n["mean"][i]) / n["sd"][i]
    return out


def outside(z: Mapping[str, float]) -> float:
    """Share of the numbers beyond the corridor."""
    return float(np.mean([abs(v) > LIMIT for v in z.values()])) if z else float("nan")
