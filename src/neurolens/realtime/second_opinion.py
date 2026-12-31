"""Silent second opinion of the monitor (increment 192, D242): the model of increment 191 is run next to the present one and only written
to a file. It changes no alarm and is shown nowhere: a doctor who saw it would no longer answer independently."""
from __future__ import annotations

from collections import deque
from itertools import islice
from pathlib import Path

import numpy as np

HOLD_S = 5.0        # the filter distorts the last seconds of a window (docs/increment192_report.md); this model was trained without that
MODEL = "configs/models/ictal_gbm_realtime_v3.json"


class SecondOpinion:
    """``update`` after every window of the monitor: one line per second with the smoothed probability of both models."""

    def __init__(self, cfg, path: str | Path):
        from ..layer4_detect.ml_ictal import SMOOTH_EPOCHS, StreamingFeaturizerV6, load_model
        from ..pipeline.pipeline import LOUD_START

        self.model, self.path, self.error = load_model(cfg.ml_model_path(MODEL)), Path(path), None
        self._feat, self._p, self._times = StreamingFeaturizerV6(LOUD_START), deque(maxlen=SMOOTH_EPOCHS), deque()
        self._last = -np.inf

    def update(self, t0: float, feats, analysis, present) -> None:
        """``present``: the detector of the monitor (its trace holds the same seconds). Never raises; after a failure it stays silent."""
        if self.error:
            return
        try:
            self._update(t0, feats, analysis, present)
        except Exception as exc:  # noqa: BLE001 - it must not touch the alarms
            self.error = f"{type(exc).__name__}: {exc}"[:200]

    def _update(self, t0, feats, analysis, present) -> None:
        from ..layer1_ingest.electrodes import is_eeg_channel
        from ..layer3_features.epoch_fast import channel_rhythm

        et = t0 + np.asarray(feats.epoch_times, float)
        end = t0 + np.asarray(analysis.signal).shape[1] / analysis.sampling_rate_hz
        new = (et > self._last + 1e-6) & (et + 1 <= end - HOLD_S + 1e-6)              # an epoch reaches 1 s behind its middle
        if not new.any():
            return
        self._last = float(et[new][-1])
        self._times.extend(et[new].tolist())
        eeg = [i for i, n in enumerate(analysis.channel_names) if is_eeg_channel(n)]
        rho = channel_rhythm(np.asarray(analysis.signal, float)[eeg], analysis.sampling_rate_hz, len(et))
        X = self._feat.push(np.asarray(feats.epoch_rms)[new], np.asarray(feats.epoch_band_conc)[new], np.asarray(feats.epoch_domfreq)[new],
                            {k: np.asarray(v)[new] for k, v in feats.epoch_relpow.items()}, rho[new])
        if len(X) == 0:
            return
        k = len(X) + 64
        said = dict(zip(np.round(list(islice(reversed(present.trace_t), k)), 3), islice(reversed(present.trace_p), k)))
        lines = []
        for p in self.model.predict_proba(X):
            self._p.append(float(p))
            t = self._times.popleft()
            lines.append(f"{t:g},{said[round(t, 3)]:.4f},{np.mean(self._p):.4f}\n")       # a second that the monitor does not have is an error
        first = not self.path.exists()
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(("t_s,present,second\n" if first else "") + "".join(lines))
