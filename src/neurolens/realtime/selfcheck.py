"""Stream self-diagnosis for real-time monitoring (increment 131): is the *input* reliable enough for "no alarm" to mean anything?

Per chunk it checks: data gaps/overlaps (sample loss), non-finite values, flat channels (lead-off / disconnected), saturated or very noisy channels,
stalled stream and clock drift (only when wall-clock times are supplied).  It never changes the analysis; it produces a status
``ok`` / ``degraded`` / ``unreliable`` with reasons (RU/UZ) so the monitor can state that absence of alarms is not evidence of absence of seizures.
The limits are working conventions (not clinical thresholds) and are listed in ``LIMITS``; check on real clinical streams is pending.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

LIMITS = {
    "gap_tol_s": 0.05,            # |t_start - expected| above this = gap (positive) or overlap (negative)
    "flat_window_s": 10.0,        # a channel is flat when its SD over this span is below flat_sd_uv
    "flat_sd_uv": 0.1,
    "sat_abs_uv": 2000.0,         # median |x| over the span above this = saturated / railed
    "noisy_sd_uv": 500.0,         # SD over the span above this = very noisy
    "stall_factor": 3.0,          # wall-clock gap > factor x chunk duration (min 2 s) = stalled
    "drift_span_s": 60.0,         # clock drift evaluated over at least this much stream time
    "drift_tol": 0.02,            # |stream_dt / wall_dt - 1| above this = drift
    "recent_s": 30.0,             # gaps/stalls this recent make the status 'unreliable'
    "bad_channel_fraction": 0.5,  # this share of channels flagged = 'unreliable'
}

TEXT = {
    "data_gap": ("пропуск данных (потеря отсчётов)", "ma'lumotlar uzilishi (hisoblar yo‘qotilgan)"),
    "data_overlap": ("наложение/повтор данных", "ma'lumotlar takrorlanishi"),
    "non_finite": ("нечисловые значения (NaN/Inf)", "sonli bo‘lmagan qiymatlar (NaN/Inf)"),
    "channel_flat": ("плоский канал (обрыв/отведение не подключено)", "tekis kanal (ulanmagan)"),
    "channel_saturated": ("канал в насыщении", "kanal to‘yingan"),
    "channel_noisy": ("очень шумный канал", "juda shovqinli kanal"),
    "stream_stalled": ("поток остановился (нет данных)", "oqim to‘xtadi"),
    "clock_drift": ("расхождение часов потока и системы", "oqim va tizim soatlari farqi"),
}


@dataclass
class Issue:
    kind: str
    t_s: float
    channel: str | None = None
    detail: str = ""


@dataclass
class StreamSelfCheck:
    channel_names: list[str]
    fs: float
    limits: dict = field(default_factory=lambda: dict(LIMITS))
    issues: list[Issue] = field(default_factory=list)

    def __post_init__(self):
        n = int(round(self.limits["flat_window_s"] * self.fs))
        self._buf = [deque(maxlen=max(2, n)) for _ in self.channel_names]
        self._expected: float | None = None
        self._t_now = 0.0
        self._wall0: tuple[float, float] | None = None   # (stream_t, wall_t) at start
        self._last_wall: float | None = None
        self._last_dur = 0.0
        self._drift_flagged = False
        self._seen: set[tuple[str, str | None]] = set()

    def _add(self, kind, t, ch=None, detail="", once=False):
        key = (kind, ch)
        if once and key in self._seen:
            return
        self._seen.add(key)
        self.issues.append(Issue(kind, round(float(t), 2), ch, detail))

    def update(self, data: np.ndarray, t_start: float, wall_s: float | None = None) -> None:
        """``data`` [channels][samples]; ``t_start`` stream time of its first sample (s); ``wall_s`` optional monotonic wall-clock time of arrival (s)."""
        L = self.limits
        n = data.shape[1]
        dur = n / self.fs
        if self._expected is not None:
            d = t_start - self._expected
            if d > L["gap_tol_s"]:
                self._add("data_gap", t_start, detail=f"{d:.2f} s")
            elif d < -L["gap_tol_s"]:
                self._add("data_overlap", t_start, detail=f"{-d:.2f} s")
        self._expected = t_start + dur
        self._t_now = t_start + dur
        if not np.all(np.isfinite(data)):
            self._add("non_finite", t_start, detail="in chunk")
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        for i, ch in enumerate(self.channel_names):
            self._buf[i].extend(data[i].tolist())
            b = self._buf[i]
            if len(b) < b.maxlen:
                continue
            x = np.asarray(b)
            sd = float(np.std(x))
            if sd < L["flat_sd_uv"]:
                self._add("channel_flat", self._t_now, ch, once=True)
            elif ch.upper() in ("ECG", "EKG"):
                continue      # increment 165: the two limits below are for the EEG; an ECG often has a large offset, and the page says itself when it cannot be read
            elif float(np.median(np.abs(x))) > L["sat_abs_uv"]:
                self._add("channel_saturated", self._t_now, ch, once=True)
            elif sd > L["noisy_sd_uv"]:
                self._add("channel_noisy", self._t_now, ch, once=True)
        if wall_s is not None:
            if self._last_wall is not None and wall_s - self._last_wall > max(2.0, L["stall_factor"] * self._last_dur):
                self._add("stream_stalled", self._t_now, detail=f"{wall_s - self._last_wall:.1f} s")
            self._last_wall, self._last_dur = wall_s, dur
            if self._wall0 is None:
                self._wall0 = (t_start, wall_s)
            elif not self._drift_flagged and self._t_now - self._wall0[0] >= L["drift_span_s"] and wall_s > self._wall0[1]:
                ratio = (self._t_now - self._wall0[0]) / (wall_s - self._wall0[1])
                if abs(ratio - 1) > L["drift_tol"]:
                    self._drift_flagged = True
                    self._add("clock_drift", self._t_now, detail=f"ratio {ratio:.3f}")

    def status(self) -> dict:
        L, t = self.limits, self._t_now
        bad_ch = {i.channel for i in self.issues if i.channel}
        recent = [i for i in self.issues if i.kind in ("data_gap", "data_overlap", "stream_stalled", "non_finite") and t - i.t_s <= L["recent_s"]]
        unreliable = bool(recent) or (len(self.channel_names) > 0 and len(bad_ch) / len(self.channel_names) >= L["bad_channel_fraction"])
        level = "unreliable" if unreliable else "degraded" if self.issues else "ok"
        kinds = sorted({i.kind for i in self.issues})
        return {"status": level, "n_issues": len(self.issues), "bad_channels": sorted(bad_ch), "kinds": kinds,
                "reasons_ru": [TEXT[k][0] for k in kinds], "reasons_uz": [TEXT[k][1] for k in kinds],
                "note_ru": "Входные данные ненадёжны: отсутствие тревог не означает отсутствия приступов." if unreliable else "",
                "note_uz": "Kirish ma'lumotlari ishonchsiz: tavsiyalar yo‘qligi tutqanoq yo‘qligini bildirmaydi." if unreliable else ""}
