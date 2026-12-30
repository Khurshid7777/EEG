"""Learned ictal detector inside the streaming monitor (increment 10).

Each analysis window contributes only its *new* epochs (those after the last
epoch already seen) — the same epoch stream the real-time model was trained
and evaluated on. Features come from :class:`StreamingFeaturizer` (identical to
offline ``featurize``), probabilities are smoothed causally, and while a run of
``min_epochs`` epochs above ``threshold`` is ongoing an ictal event is emitted
for the current window (the AlarmManager then applies refractory/caps).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..contracts.events import Event, EventEvidence, Localization
from ..layer4_detect.base import LABELS
from ..layer4_detect.ml_ictal import (
    FEATURE_NAMES_V5, SMOOTH_EPOCHS, StreamingFeaturizer, StreamingFeaturizerV5,
)


class StreamingIctalML:
    code = "ictal_ml"

    MAX_TRACE = 500_000   # epochs kept for the probability trace (increment 142)

    def __init__(self, model, threshold: float, min_epochs: int, smooth: int = SMOOTH_EPOCHS, record: bool = True, loud_start: float | None = None):
        self.model = model
        self.threshold = float(threshold)
        self.min_epochs = int(min_epochs)
        # increment 27: models over feature version 5 also need epoch rhythmicity
        self.needs_rhythm = list(getattr(model, "feature_names", [])) == FEATURE_NAMES_V5
        self._feat = StreamingFeaturizerV5() if self.needs_rhythm else StreamingFeaturizer(loud_start)
        self._pending_times: deque[float] = deque()
        self._p = deque(maxlen=smooth)
        self._last_t = -np.inf
        self._run_start: float | None = None
        self._run_len = 0
        self._run_p: list[float] = []
        self._last_epoch_t = 0.0
        self.record = bool(record)
        self.trace_t: deque[float] = deque(maxlen=self.MAX_TRACE)
        self.trace_p: deque[float] = deque(maxlen=self.MAX_TRACE)
        self.n_scored = 0

    def update(self, t0: float, feats) -> list[Event]:
        """Consume the new epochs of a window starting at stream time ``t0``;
        return an ictal event (times relative to ``t0``) while a qualifying run
        is active at the newest epoch."""
        et = t0 + np.asarray(feats.epoch_times, float)
        new = et > self._last_t + 1e-6
        if new.any():
            self._last_t = float(et[new][-1])
            self._pending_times.extend(et[new].tolist())
            args = (np.asarray(feats.epoch_rms)[new], np.asarray(feats.epoch_band_conc)[new],
                    np.asarray(feats.epoch_domfreq)[new],
                    {k: np.asarray(v)[new] for k, v in feats.epoch_relpow.items()})
            if self.needs_rhythm:
                args = args + (np.asarray(feats.extra["epoch_rhythm"])[new],)
            X = self._feat.push(*args)
            if len(X):
                for t, p in zip([self._pending_times.popleft() for _ in range(len(X))],
                                self.model.predict_proba(X)):
                    self._p.append(float(p))
                    self._last_epoch_t = t
                    self.n_scored += 1
                    if self.record:
                        self.trace_t.append(float(t))
                        self.trace_p.append(float(np.mean(self._p)))
                    if float(np.mean(self._p)) >= self.threshold:
                        if self._run_start is None:
                            self._run_start, self._run_p = t, []
                        self._run_len += 1
                        self._run_p.append(float(p))
                    else:
                        self._run_start, self._run_len, self._run_p = None, 0, []
        if self._run_start is None or self._run_len < self.min_epochs:
            return []
        conf = float(np.clip(np.mean(self._run_p), 0.5, 0.99))
        ru, uz = LABELS.get(self.code, (self.code, self.code))
        return [Event(
            code=self.code, label_ru=ru, label_uz=uz, group="ictal",
            localization=Localization(channels=list(getattr(feats, "eeg_channels", []))),
            t_start=max(0.0, self._run_start - t0), t_end=max(0.0, self._last_epoch_t - t0),
            confidence=conf,
            evidence=[EventEvidence(feature="ml_probability", value=round(conf, 3),
                                    reference=f">= {self.threshold} for >= {self.min_epochs} epochs")],
            metadata={"run_epochs": self._run_len, "detector": "learned (streaming)"},
        )]

    def probability_trace(self, detector: str, max_bins: int = 720) -> dict | None:
        """Smoothed probability per time bin (max and mean), or ``None`` when nothing was recorded (increment 142)."""
        if not self.record or not self.trace_t:
            return None
        t = np.asarray(self.trace_t, float)
        p = np.asarray(self.trace_p, float)
        spacing = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        span = float(t[-1] - t[0]) + spacing
        nb = int(max(1, min(max_bins, np.ceil(span / spacing))))
        bin_s = span / nb
        idx = np.minimum(nb - 1, ((t - t[0]) / bin_s).astype(int))
        pmax = np.full(nb, np.nan)
        psum = np.zeros(nb)
        cnt = np.zeros(nb)
        for b in range(nb):
            sel = idx == b
            if sel.any():
                pmax[b] = float(p[sel].max())
                psum[b] = float(p[sel].sum())
                cnt[b] = float(sel.sum())
        pmean = np.where(cnt > 0, psum / np.maximum(cnt, 1), np.nan)
        fill = lambda a: [0.0 if not np.isfinite(v) else round(float(v), 3) for v in a]  # noqa: E731
        return {"detector": detector, "threshold": self.threshold, "min_epochs": self.min_epochs, "smooth_epochs": int(self._p.maxlen or 1),
                "n_epochs": int(self.n_scored), "bin_s": round(bin_s, 3), "t0": round(float(t[0]), 3), "p_max": fill(pmax), "p_mean": fill(pmean)}
