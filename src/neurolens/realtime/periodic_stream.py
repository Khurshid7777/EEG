"""Periodic discharges in the streaming monitor (increment 161): the detector of repeating shapes (D206, D207) reading causally.

The first detector sees one 30 s window, takes sharp bends and finds at most 14% of imitated discharges. This one needs a
background and a pulse of several minutes, so it runs beside the windows of the monitor:

1. raw samples are filtered, referenced and brought to 128 Hz minute by minute, with 10 s before and 5 s after each minute;
2. the last 20 minutes are kept (the length the detector was trained on) with the beats of the ECG channel, if there is one;
3. once a minute the background and the pulse are measured anew over all that is kept, and only the 16 s windows not seen before
   are searched. The first search comes after 5 minutes and covers them all.

Model and thresholds are those of the recordings. A pattern is reported 5 to 80 s after its first ten seconds.
"""
from __future__ import annotations

import numpy as np

from ..contracts.config import FilterConfig, Thresholds
from ..contracts.events import Event
from ..contracts.signal import PatientInfo, UnifiedSignal
from ..layer2_preprocess.artifacts import _detect_qrs
from ..layer2_preprocess.filters import apply_filters
from ..layer2_preprocess.reref import rereference
from ..layer4_detect import periodic_discharges as shapes

MINUTE_S, BEFORE_S, AFTER_S = 60, 10, 5
START_S, KEEP_S = 300, 1200
FLAT_UV, FLAT_SHARE = .1, .1                # a second without a signal; with more of them than this the background is measured anew
RINGING_S = 3                               # of the filters when the signal comes back
MAX_CHAINS = 20_000                         # for the summary of a run of many days


class StreamingPeriodic:
    def __init__(self, model, thresholds: Thresholds, filters: FilterConfig, channel_names: list[str], fs: float, patient: PatientInfo | None = None):
        self.model, self.thr, self.filters = model, thresholds, filters
        self.names, self.fs = list(channel_names), float(fs)
        self.patient = patient or PatientInfo()
        self.band = shapes.heart_band(self.patient.age_years)
        self._ecg = next((i for i, n in enumerate(self.names) if n.upper() in ("ECG", "EKG")), None)
        self._raw, self._raw_at = [], 0                         # chunks and the sample the first one starts with
        self._have = 0                                          # samples received
        self.done_s = 0                                         # seconds brought to 128 Hz
        self.x, self.start_s = np.zeros((19, 0), np.float32), 0
        self.qrs: list[float] = []
        self._next = 0                                          # first sample (128 Hz) of the next window to search
        self.searched_s = 0.0
        self.chains: list[dict] = []

    @staticmethod
    def readable(channel_names: list[str]) -> bool:
        return set(shapes.CHANNELS) <= {c.upper() for c in channel_names}

    def push(self, data: np.ndarray) -> list[Event]:
        """Takes the next samples; returns the marks found in them, times from the start of the stream."""
        self._raw.append(np.nan_to_num(np.asarray(data, np.float32), nan=0.0, posinf=0.0, neginf=0.0))
        self._have += data.shape[1]
        out: list[Event] = []
        while self._have >= round((self.done_s + MINUTE_S + AFTER_S) * self.fs):
            self._prepare_minute()
            if self.done_s - self.start_s >= START_S:
                out += self._search()
        return out

    def _prepare_minute(self) -> None:
        t0, t1 = self.done_s, self.done_s + MINUTE_S
        a = max(0, t0 - BEFORE_S)
        raw = self._raw[0] if len(self._raw) == 1 else np.concatenate(self._raw, axis=1)
        part = raw[:, round(a * self.fs) - self._raw_at:round((t1 + AFTER_S) * self.fs) - self._raw_at]
        sig = apply_filters(UnifiedSignal(signal=part, sampling_rate_hz=self.fs, channel_names=self.names, patient=self.patient), self.filters)
        x = shapes.prepare(rereference(sig, "average"))
        n0 = int((t0 - a) * shapes.FS)
        self.x = np.concatenate([self.x, x[:, n0:n0 + int(MINUTE_S * shapes.FS)].astype(np.float32)], axis=1)
        if self._ecg is not None:
            last = self.qrs[-1] if self.qrs else -1.0
            self.qrs += [t + a for t in _detect_qrs(sig.signal[self._ecg].astype(np.float64), self.fs)[1] if max(t0, last + .33) <= t + a < t1]
        self.done_s = t1
        keep = round((t1 - BEFORE_S) * self.fs)
        self._raw, self._raw_at = [raw[:, keep - self._raw_at:].copy()], keep
        self._forget(max(self.start_s, self.done_s - KEEP_S))
        sec = self.x.reshape(19, -1, int(shapes.FS))
        flat = np.median(sec.std(2), axis=0) < FLAT_UV
        if flat.mean() > FLAT_SHARE:                            # electrodes were off: what is left is not the background
            self._forget(min(self.done_s, self.start_s + int(np.flatnonzero(flat)[-1]) + 1 + RINGING_S))

    def _forget(self, before_s: int) -> None:
        self.x = self.x[:, int((before_s - self.start_s) * shapes.FS):]
        self.start_s = before_s
        self.qrs = [t for t in self.qrs if t >= before_s]
        self._next = max(self._next, int(before_s * shapes.FS))

    def _search(self) -> list[Event]:
        at, w, hop = int(self.start_s * shapes.FS), int(shapes.WIN_S * shapes.FS), int(shapes.HOP_S * shapes.FS)
        first = self._next - at
        found = shapes.piece_chains(self.x.astype(np.float64), self.band, np.asarray(self.qrs) - self.start_s if self.qrs else None,
                                    self.thr.periodic_pulse_warning, first)
        count = max(0, (self.x.shape[1] - w - first) // hop + 1)
        self._next += count * hop
        self.searched_s += count * shapes.HOP_S
        new = [{**c, "t0": c["t0"] + self.start_s, "t1": c["t1"] + self.start_s} for c in shapes.score(found, self.model)
               if c["score"] >= self.model.meta["review_threshold"]]
        for c in new:
            del c["x"]
        self.chains = (self.chains + new)[-MAX_CHAINS:]
        return shapes.events(new, self.model, KEEP_S, self.thr)

    def signal(self, t0: float, t1: float) -> UnifiedSignal:
        """What was searched between two times (average reference, 128 Hz), for the picture of an alarm."""
        a, b = (int((t - self.start_s) * shapes.FS) for t in (max(t0, self.start_s), min(t1, self.done_s)))
        return UnifiedSignal(signal=self.x[:, a:b], sampling_rate_hz=shapes.FS, channel_names=[shapes._NAMES[c] for c in shapes.CHANNELS],
                             reference="average", patient=self.patient)

    def patterns(self) -> list[Event]:
        """All marks of the run, joined as on a recording."""
        return shapes.events(self.chains, self.model, max(self.done_s, 1), self.thr)
