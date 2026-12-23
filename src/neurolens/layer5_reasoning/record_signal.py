"""Record-level abnormality score that also reads the signal itself (increment 153).

``record_model`` weighs ~40 summary numbers of the pipeline. This module adds two views of the whole routine recording:
the spectrum of every electrode (level, spread over time, left-right differences) and the links between electrodes
(covariance per frequency band). Every feature is relative, so the recorder's gain does not matter. Two frozen models
score them - randomized trees on the spectrum, a kernel machine on the links - and the three scores are averaged on a
common scale. Numpy inference from one .npz file (no pickles).
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import resample_poly

ELECTRODES = ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2")
SAME = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
FS, EPOCH_S = 128, 4
VIEWS = (("signal_spectrum", "спектр сигнала по электродам", "elektrodlar bo‘yicha signal spektri", "signal spectrum by electrode"),
         ("signal_links", "связи между электродами", "elektrodlar orasidagi bog‘lanishlar", "links between electrodes"))
BANDS = ((1, 2.5), (2.5, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 20), (20, 35))
PAIRS = ((0, 1), (2, 6), (3, 5), (7, 11), (8, 10), (12, 16), (13, 15), (17, 18))
REGIONS = ((0, 1), (2, 3), (4,), (5, 6), (7, 8), (9,), (10, 11), (12, 13), (14,), (15, 16), (17, 18))
ZONES = ((12, 13, 14, 15, 16, 17, 18), (0, 1, 2, 3, 4, 5, 6), (7, 8, 9, 10, 11))     # back, front, centre
MIN_EPOCHS = 15             # a minute of signal
MIN_CLEAN = 20              # fewer clean epochs than this: all epochs are used
FLAT = 0.02                 # of the record's median amplitude


def _links(x: np.ndarray) -> np.ndarray:
    """Matrix logarithm of a covariance (trace 1), upper triangle with the usual sqrt(2) weight off the diagonal."""
    w, v = np.linalg.eigh(x + np.eye(len(x)) * 1e-4 / len(x))
    i, j = np.triu_indices(len(x))
    return ((v * np.log(w)) @ v.T)[i, j] * np.where(i == j, 1.0, np.sqrt(2))


def signal_features(data: np.ndarray, fs: float, channel_names: list[str]) -> Optional[dict[str, np.ndarray]]:
    """``data``: the band-passed recording (channels x samples), any reference. None when an electrode of the 10-20
    set is missing or flat, or the recording is under a minute: the summary model decides alone then."""
    names = [SAME.get(n, n) for n in channel_names]
    if any(c not in names for c in ELECTRODES):
        return None
    x = np.asarray(data)[[names.index(c) for c in ELECTRODES]].astype(np.float64)
    sd = x.std(1)
    if (sd < FLAT * np.median(sd)).any():           # before re-referencing: a dead electrode would look alive after it
        return None
    f = Fraction(FS / fs).limit_denominator(1000)
    x = resample_poly(x, f.numerator, f.denominator, axis=1)
    x -= x.mean(0)
    size = EPOCH_S * FS
    n = x.shape[1] // size
    if n < MIN_EPOCHS:
        return None
    ep = x[:, :n * size].reshape(len(x), n, size).transpose(1, 0, 2)
    amp = ep.std(2)
    med = np.median(amp, axis=0)
    level = float(np.median(med))
    if not np.isfinite(level) or level <= 0 or (med < FLAT * level).any():
        return None
    clean = ~((amp > 5 * med).any(1) | (np.abs(ep).max(2) > 25 * level).any(1) | (amp < FLAT * level).any(1))
    if clean.sum() < MIN_CLEAN:
        clean = (amp >= FLAT * level).all(1)
        if clean.sum() < MIN_EPOCHS:
            return None
    ep, amp = ep[clean], amp[clean]

    spec = np.fft.rfft(ep * np.hanning(size), axis=2)
    power = np.abs(spec) ** 2 + 1e-9 * level ** 2
    cut = [(int(a * EPOCH_S), int(b * EPOCH_S)) for a, b in BANDS]
    band = np.stack([power[:, :, a:b].sum(2) for a, b in cut], 2)
    share = np.log(band / band.sum(2, keepdims=True))
    region = np.stack([share[:, list(r)].mean(1) for r in REGIONS], 1)
    mid = np.median(region, 0)
    side = np.median(np.stack([np.log(band[:, a] / band[:, b]) for a, b in PAIRS], 1), 0)
    la = np.log(amp)
    la -= np.median(la)
    peaky = np.log((ep ** 4).mean(2) / (ep ** 2).mean(2) ** 2)
    out = [np.median(share, 0), *(np.quantile(region, q, axis=0) - mid for q in (.1, .25, .75, .9)), side, np.abs(side),
           np.median(la, 0), np.quantile(la, .95, axis=0) - np.median(la, 0),
           np.median(peaky, 0), np.quantile(peaky, .95, axis=0), peaky.max(0)]
    mean = np.median(power, 0)[:, EPOCH_S:EPOCH_S + 80]                     # 1-21 Hz, half-hertz steps
    for z in ZONES:
        s = mean[list(z)].mean(0).reshape(-1, 2).mean(1)
        out.append(np.log(s / s.sum()))

    links = []
    for a, b in cut:
        k = spec[:, :, a:b]
        c = np.einsum("eif,ejf->eij", k, k.conj()).real
        links.append(_links((c / np.trace(c, axis1=1, axis2=2)[:, None, None]).mean(0)))
    return {"spectrum": np.concatenate([np.ravel(v) for v in out]).astype(np.float32), "links": np.concatenate(links).astype(np.float32)}


def with_age(x: np.ndarray, age: float) -> np.ndarray:
    return np.concatenate([x, [np.log(age + 1), age / 50, age < 12, age < 6, age >= 60, min(age, 20) / 20]]).astype(np.float64)


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


class RecordSignalModel:
    """Frozen: trees on "spectrum", kernel machine on "links", scale of each score, final calibration."""

    def __init__(self, arrays: dict):
        self.a = {k: np.asarray(v) for k, v in arrays.items() if k != "meta"}
        self.meta = json.loads(str(arrays["meta"]))

    @classmethod
    def load(cls, path: str | Path) -> "RecordSignalModel":
        with np.load(path, allow_pickle=False) as z:
            return cls({k: z[k] for k in z.files})

    def trees(self, x: np.ndarray) -> float:
        a, node = self.a, self.a["root"].astype(int)
        while True:
            go = a["left"][node] >= 0
            if not go.any():
                return float(a["value"][node].mean())
            low = x[a["feature"][node]].astype(np.float32) <= a["threshold"][node]
            node = np.where(go, np.where(low, a["left"][node], a["right"][node]), node)

    def kernel(self, x: np.ndarray) -> float:
        a = self.a
        d = a["support"] - (x - a["mean"]) / a["scale"]
        return float(np.exp(-float(a["gamma"]) * (d ** 2).sum(1)) @ a["dual"] + a["intercept"])

    def scores(self, summary_p: float, feats: dict, age: float) -> np.ndarray:
        """The three scores, before scaling: summary model, spectrum, links."""
        return np.array([logit(summary_p), logit(self.trees(with_age(feats["spectrum"], age))), self.kernel(with_age(feats["links"], age))])

    def _scaled(self, summary_p: float, feats: dict, age: float) -> np.ndarray:
        return (self.scores(summary_p, feats, age) - self.a["center"]) / self.a["spread"]

    def reasons(self, summary_p: float, feats: dict, age: float, summary_reasons: list[dict]) -> list[dict]:
        """What raised the score: the views above the average of the development records, highest first; the summary
        model stands for its own reasons."""
        z, out = self._scaled(summary_p, feats, age), []
        for i in np.argsort(-z):
            if z[i] <= 0:
                break
            if i == 0:
                out += summary_reasons
            else:
                code, ru, uz, en = VIEWS[i - 1]
                out.append({"feature": code, "value": round(float(z[i]), 3), "label_ru": ru, "label_uz": uz, "label_en": en})
        return out

    def probability(self, summary_p: float, feats: dict, age: float) -> float:
        z = self._scaled(summary_p, feats, age).mean()
        return float(1 / (1 + np.exp(-(self.a["final"][0] * z + self.a["final"][1]))))
