"""Real-time cEEG monitor (TZ §2 sub-mode, §10, §16).

Consumes a stream, runs a lightweight per-window analysis (filter -> features ->
seizure/suppression/IIC detectors), and raises alarms via the AlarmManager.
Accumulates seizure burden and per-window latency across the session, and
attaches an EEG fragment (montage PNG) to every alarm for verification.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np

from ..contracts.alarms import AlarmSeverity, AlarmType, MonitorSummary, PeriodicPattern, PeriodicSearch
from ..contracts.events import DetectionResult, Event, SeizureBurden
from ..contracts.report import Bilingual
from ..contracts.signal import PatientInfo, UnifiedSignal
from ..critical.safety import SIDES
from ..layer2_preprocess.filters import apply_filters
from ..layer2_preprocess.montage_engine import MontageEngine
from ..layer2_preprocess.reref import rereference
from ..layer3_features.feature_set import compute_features
from ..layer4_detect.base import Detector
from ..layer4_detect.ictal import IctalRhythmDetector
from ..layer4_detect.periodic import PeriodicPatternDetector
from ..layer4_detect.registry import run_detectors
from ..layer4_detect.suppression_events import BurstSuppressionDetector
from ..outputs.plots import plot_montage_with_events
from ..pipeline.config_loader import ConfigBundle, load_configs
from .alarms import AlarmCandidate, AlarmManager
from .buffer import WindowBuffer
from .stream import StreamSource

from ..layer4_detect.status_criteria import status_epilepticus

_MSG = {
    AlarmType.SEIZURE: Bilingual(
        ru="Зарегистрирована судорожная активность — требуется верификация врачом.",
        uz="Tutqanoq faolligi qayd etildi — shifokor tekshiruvi zarur.",
    ),
    AlarmType.STATUS_EPILEPTICUS: Bilingual(
        ru="Подозрение на эпилептический статус (накопленная судорожная нагрузка).",
        uz="Epileptik status shubhasi (to‘plangan tutqanoq yuki).",
    ),
    AlarmType.IIC: Bilingual(
        ru="Периодический паттерн на иктально-интериктальном континууме (IIC).",
        uz="Iktal-interiktal kontinuumdagi davriy pattern (IIC).",
    ),
    AlarmType.BURST_SUPPRESSION: Bilingual(
        ru="Паттерн «вспышка-подавление» — тяжёлое повреждение против седации/гипотермии.",
        uz="“Portlash-bostirish” patterni — og‘ir shikast yoki sedatsiya/gipotermiya.",
    ),
}

# Increment 47 (D89): the status alarm needs >= 10 min of continuously detected seizure activity
# (or >= 12 min in an hour); the detector covers long seizures with gaps and missed both known
# status records (chb11 in development, AUBMC p11 in the test) while raising no false status.
STATUS_ALARM_NOTE = Bilingual(
    ru="Тревога «эпилептический статус» требует ≥ 10 мин непрерывно распознанной судорожной "
       "активности (или ≥ 12 мин за час). Длительный приступ детектор распознаёт с разрывами, "
       "поэтому отсутствие тревоги о статусе статус не исключает: при подозрении на длительный "
       "приступ просмотрите запись.",
    uz="“Epileptik status” signali ≥ 10 daqiqa uzluksiz aniqlangan tutqanoq faolligini (yoki "
       "soatiga ≥ 12 daqiqa) talab qiladi. Uzoq tutqanoqni detektor uzilishlar bilan aniqlaydi, "
       "shuning uchun status signalining yo‘qligi statusni istisno qilmaydi: uzoq tutqanoqqa "
       "shubha bo‘lsa, yozuvni ko‘zdan kechiring.",
)


# Increment 161: what the absence of an alarm about periodic discharges means.
PERIODIC_NOTE = Bilingual(
    ru="Периодические разряды программа начинает искать через 5 минут после начала записи. Отсутствие тревоги не означает, что разрядов нет: "
       "на записях с разметкой врача поиск не проверен.",
    uz="Davriy razryadlarni dastur yozuv boshlanganidan 5 daqiqa o‘tgach izlay boshlaydi. Signal yo‘qligi razryadlar yo‘q degani emas: "
       "qidiruv shifokor belgilagan yozuvlarda tekshirilmagan.",
    en="The search for periodic discharges starts 5 minutes into the recording. No alarm does not mean that there are none: "
       "the search has not been checked on recordings marked by a physician.",
)


def periodic_message(e: Event) -> Bilingual:
    (ru, uz, en), hz = SIDES[e.localization.lateralization], e.acns.frequency_hz
    if e.metadata.get("periodic_doubt") == "no_ecg":
        n = round(hz * 60)
        return Bilingual(
            ru=f"Волны повторяются ровно, около {n} в минуту. Они приняты за пульс, но читаемого канала ЭКГ нет. Сравните с пульсом пациента: "
               "если частота другая, это могут быть периодические разряды.",
            uz=f"To‘lqinlar bir tekis takrorlanadi, daqiqasiga taxminan {n}. Ular puls deb olindi, lekin o‘qiladigan EKG kanali yo‘q. Bemorning pulsi bilan "
               "solishtiring: chastota boshqa bo‘lsa, bu davriy razryadlar bo‘lishi mumkin.",
            en=f"Waves repeat steadily, about {n} per minute. They were taken for the pulse, but there is no readable ECG channel. Compare with the patient's "
               "pulse: if the rate differs, these may be periodic discharges.")
    fast = e.acns.iic
    return Bilingual(
        ru=f"Похоже на периодические разряды {ru}, около {hz} в секунду. " + ("При такой частоте возможен приступ. " if fast else "") + "Просмотрите запись.",
        uz=f"Davriy razryadlarga o‘xshaydi {uz}, sekundiga taxminan {hz}. " + ("Bunday chastotada tutqanoq bo‘lishi mumkin. " if fast else "") + "Yozuvni ko‘rib chiqing.",
        en=f"Looks like periodic discharges {en}, about {hz} per second. " + ("At this rate a seizure is possible. " if fast else "") + "Review the recording.")


class RealtimeMonitor:
    def __init__(
        self,
        config: ConfigBundle | None = None,
        montage_name: str = "double_banana",
        detectors: list[Detector] | None = None,
        channels: list[str] | None = None,
        out_dir: str | Path | None = None,
        learned: Optional[bool] = None,
        patient: Optional[PatientInfo] = None,
    ):
        self.cfg = config or load_configs()
        self.montage_name = montage_name
        self.detectors = detectors or [
            IctalRhythmDetector(), BurstSuppressionDetector(), PeriodicPatternDetector(),
        ]
        # learned seizure detector (configs/ml.yaml); learned=None follows the config
        ml_mode = self.cfg.ml.realtime
        use_ml = (ml_mode is not None and ml_mode.enabled) if learned is None else bool(learned)
        neonate = patient is not None and patient.postmenstrual_age_weeks is not None
        # electrodes to analyse (None = all); set by the learned detector's mode (increment 30)
        self.channels: Optional[list[str]] = list(channels) if channels else None
        self._names: Optional[list[str]] = None  # channels analysed in the current run
        self._set_warning: Optional[str] = None
        self.rhythm_features = False  # increment 27: compute epoch rhythmicity (traces for training)
        self._neonate = neonate
        self._patient = patient
        if neonate:
            from ..layer3_features.norms import NormsEngine

            self._norms = NormsEngine(self.cfg.norms)
        if learned is None and neonate and self.cfg.ml.neonatal is not None:
            # neonatal routing (configs/ml.yaml neonatal.realtime): general / threshold / neonatal
            ml_mode = self.cfg.ml.select("realtime", neonate=True)
            use_ml = ml_mode is not None
        self._ml = None
        self._ml_cal = None
        self._rt = self.cfg.realtime
        if use_ml:
            if ml_mode is None:
                raise ValueError("learned=True but configs/ml.yaml has no realtime section")
            from ..layer4_detect.ml_ictal import load_model
            from ..pipeline.pipeline import LOUD_START
            from .ml_stream import StreamingIctalML

            self._ml = StreamingIctalML(load_model(self.cfg.ml_model_path(ml_mode.model)),
                                        ml_mode.threshold, ml_mode.min_epochs,
                                        loud_start=None if neonate else LOUD_START)       # increment 188 (D238)
            self._ml_name = ml_mode.model
            if ml_mode.channels and self.channels is None:
                self.channels = list(ml_mode.channels)
            if ml_mode.calibration:
                from ..calibration.calibrator import ConfidenceCalibrator

                self._ml_cal = ConfidenceCalibrator.load(self.cfg.ml_model_path(ml_mode.calibration))
            self.detectors = [d for d in self.detectors if not isinstance(d, IctalRhythmDetector)]
            # the learned detector's own gate is "run of min_epochs above threshold" (as
            # evaluated); the alarm manager must not re-gate on confidence, which is
            # a calibrated probability (~0.1-0.2 at the high-sensitivity point)
            rule = self._rt.rule_for(AlarmType.SEIZURE.value).model_copy(
                update={"persistence_windows": ml_mode.alarm_persistence_windows,
                        "min_confidence": 0.0})
            self._rt = self._rt.model_copy(update={"alarms": {**self._rt.alarms, AlarmType.SEIZURE.value: rule}})
        # increment 161: periodic discharges over the last minutes instead of a single window
        self._periodic_model = None
        thr, age = self.cfg.thresholds, patient.age_years if patient is not None else None
        if (self._rt.periodic_shapes and thr.periodic_routine_model and not neonate and (age is None or age >= thr.periodic_longterm_min_age_years)
                and any(isinstance(d, PeriodicPatternDetector) for d in self.detectors)):
            from ..layer4_detect.ml_ictal import load_model

            self._periodic_model = load_model(self.cfg.ml_model_path(thr.periodic_routine_model))
        self._periodic = None                    # StreamingPeriodic of the current run
        self._window_detectors = self.detectors
        self.out_dir = Path(out_dir) if out_dir else None
        self._seizure_intervals: list[tuple[float, float]] = []
        # rolling per-channel amplitude baseline for streaming seizure detection
        self._baseline: Optional[np.ndarray] = None
        self._baseline_alpha = 0.05  # slow EMA: a seizure does not quickly inflate it
        self._ictal = next((d for d in self.detectors if isinstance(d, IctalRhythmDetector)), None)
        # streaming operating point: base thresholds + realtime-only overrides
        self.thresholds = self.cfg.thresholds.model_copy(
            update=dict(self.cfg.realtime.threshold_overrides)
        )
        # optional per-window trace (features + rolling baseline) so evaluation can
        # replay detection/alarm gating under other thresholds without re-filtering
        self.trace: Optional[list[tuple]] = None  # (t0, t1, features, baseline)
        # increment 96: optional live observer, called after every chunk with (data, channel_names, fs, t_end_s, alarms_so_far)
        self.observer = None
        self.second = None                       # increment 192: SecondOpinion, writes a file and nothing else
        # increment 131: optional stream self-diagnosis (neurolens.realtime.selfcheck); set ``selfcheck_enabled = False`` to switch off
        self.selfcheck_enabled = True
        self.selfcheck_status: Optional[dict] = None

    def run(self, source: StreamSource) -> MonitorSummary:
        rt = self._rt
        fs = source.sampling_rate_hz
        names = list(source.channel_names)
        keep = None
        self._set_warning = None
        if self.channels is not None:
            from ..layer1_ingest.electrodes import is_eeg_channel, normalize_channel_name
            from ..pipeline.pipeline import MIN_EEG_CHANNELS

            want = {normalize_channel_name(c).upper() for c in self.channels}
            sel = [i for i, n in enumerate(names) if n.upper() in want or not is_eeg_channel(n)]
            n_set = sum(is_eeg_channel(names[i]) for i in sel)
            if n_set >= MIN_EEG_CHANNELS:
                keep = sel
                names = [names[i] for i in keep]
            else:  # the model's electrode set is not in this recording: analyse what there is
                self._set_warning = (f"model_electrode_set_incomplete:{n_set}/{len(want)}: the seizure model "
                                     "was trained on this electrode set; its alarm rate here is unverified")
        self._names = names
        buf = WindowBuffer(len(names), fs, rt.window_s, rt.step_s)
        mgr = AlarmManager(rt)
        alarms = []
        latencies: list[float] = []
        n_windows = 0
        last_t1 = 0.0

        from .selfcheck import StreamSelfCheck
        sc = StreamSelfCheck(names, fs) if self.selfcheck_enabled else None
        self.selfcheck_status = None
        self._periodic, self._window_detectors = None, self.detectors
        if self._periodic_model is not None:
            from .periodic_stream import StreamingPeriodic

            if StreamingPeriodic.readable(names):
                self._periodic = StreamingPeriodic(self._periodic_model, self.cfg.thresholds, self.cfg.filters, names, fs, self._patient)
                self._window_detectors = [d for d in self.detectors if not isinstance(d, PeriodicPatternDetector)]
        waiting: list[AlarmCandidate] = []       # periodic patterns since the last window
        search_ms = 0.0

        for chunk in source.chunks():
            if sc is not None:
                sc.update(chunk.data if keep is None else chunk.data[keep], chunk.t_start, getattr(chunk, "wall_s", None))
            if self._periodic is not None:
                t_perf = perf_counter()
                try:
                    waiting += filter(None, map(_periodic_candidate, self._periodic.push(chunk.data if keep is None else chunk.data[keep])))
                except Exception as exc:  # noqa: BLE001 - this search must not stop the seizure alarms
                    self._set_warning = f"periodic_search_stopped at {chunk.t_start:.0f} s: {type(exc).__name__}: {exc}"
                    self._periodic, self._window_detectors = None, self.detectors
                search_ms += (perf_counter() - t_perf) * 1000.0
            for window_data, start_sample in buf.push(chunk.data if keep is None else chunk.data[keep]):
                t0 = start_sample / fs
                t1 = t0 + rt.window_s
                last_t1 = t1

                t_perf = perf_counter()
                det, analysis = self._analyze(window_data, source, t0)
                if self.trace is not None:
                    self.trace[-1] = (t0, t1, *self.trace[-1])
                latency_ms = (perf_counter() - t_perf) * 1000.0 + search_ms
                search_ms = 0.0
                latencies.append(latency_ms)

                candidates = self._candidates(det, t0) + waiting
                waiting = []
                fired = mgr.process(candidates, n_windows, t0, t1, latency_ms)
                for al in fired:
                    if self._periodic is not None and al.type in _PERIODIC_TYPES:
                        mid = (al.t_start + min(al.t_end, al.t_start + rt.window_s)) / 2
                        self._attach_fragment(al, self._periodic.signal(mid - rt.window_s / 2, mid + rt.window_s / 2), DetectionResult(), rt.window_s)
                    else:
                        self._attach_fragment(al, analysis, det, rt.window_s)
                alarms.extend(fired)
                n_windows += 1
            if self.observer is not None:
                self.observer(chunk.data if keep is None else chunk.data[keep], names, fs, chunk.t_start + chunk.data.shape[1] / fs, alarms)

        if sc is not None:
            self.selfcheck_status = sc.status()
        return self._summary(source, alarms, mgr, latencies, n_windows, last_t1)

    # -- per-window analysis ---------------------------------------------
    def _analyze(self, window_data: np.ndarray, source: StreamSource, t0: float = 0.0):
        sig = UnifiedSignal(
            signal=window_data.astype(np.float32),
            sampling_rate_hz=source.sampling_rate_hz,
            channel_names=list(self._names if self._names is not None else source.channel_names),
            reference=source.reference,
        )
        filt = apply_filters(sig, self.cfg.filters)
        analysis = rereference(filt, "average")
        feats = compute_features(analysis, self.cfg.filters, rhythm=self.rhythm_features or bool(
            self._ml is not None and getattr(self._ml, "needs_rhythm", False)))

        # streaming baseline: use history (pre-update) for this window's seizure
        # detection, then slowly update it toward the current window.
        win_med = (
            np.median(feats.epoch_rms, axis=0)
            if feats.epoch_rms.size else np.zeros(len(feats.eeg_channels))
        )
        if self._baseline is None or self._baseline.shape != win_med.shape:
            self._baseline = win_med.copy()
        if self._ictal is not None:
            self._ictal.external_baseline = self._baseline.copy()
        if self.trace is not None:
            self.trace.append((feats, self._baseline.copy()))

        det = run_detectors(analysis, feats, self.thresholds, detectors=self._window_detectors)
        if self._ml is not None and len(feats.eeg_channels) > 0:  # no EEG channels: nothing to score
            ml_events = self._ml.update(t0, feats)
            if self.second is not None:
                self.second.update(t0, feats, analysis, self._ml)
            if self._ml_cal is not None:
                for e in ml_events:
                    e.metadata["confidence_raw"] = round(e.confidence, 4)
                    e.confidence = round(self._ml_cal.calibrate(e.code, e.confidence), 4)
            det.events.extend(ml_events)

        # a window 40 dB below the baseline (gap, disconnection) does not pull it down (increment 53)
        upd = (1 - self._baseline_alpha) * self._baseline + self._baseline_alpha * win_med
        self._baseline = np.where(win_med < self._baseline / 100.0, self._baseline, upd)
        return det, analysis

    # -- candidate generation --------------------------------------------
    def _candidates(self, det: DetectionResult, t0: float) -> list[AlarmCandidate]:
        cands: list[AlarmCandidate] = []

        ictal = det.by_group("ictal")
        for e in ictal:
            self._seizure_intervals.append((t0 + e.t_start, t0 + e.t_end))
            cands.append(AlarmCandidate(
                type=AlarmType.SEIZURE, severity=AlarmSeverity.CRITICAL,
                message=_MSG[AlarmType.SEIZURE], confidence=e.confidence,
                channels=e.localization.channels, evidence=[e.code], is_critical=True,
            ))
        self._seizure_intervals = _merge(self._seizure_intervals)
        if status_epilepticus(self._seizure_intervals, self._neonate)["suspected"]:
            cands.append(AlarmCandidate(
                type=AlarmType.STATUS_EPILEPTICUS, severity=AlarmSeverity.CRITICAL,
                message=_MSG[AlarmType.STATUS_EPILEPTICUS], confidence=0.9,
                evidence=["seizure_burden"], is_critical=True,
            ))

        for e in det.by_group("suppression"):
            if self._neonate and e.code == "burst_suppression":
                from ..layer4_detect.neonatal import discontinuity_abnormal_for_age

                if not discontinuity_abnormal_for_age(e, self._norms, self._patient):
                    continue  # discontinuity normal for the postmenstrual age
            critical = not (self._neonate and self._rt.neonatal_background_alarms == "review")
            cands.append(AlarmCandidate(
                type=AlarmType.BURST_SUPPRESSION,
                severity=AlarmSeverity.CRITICAL if critical else AlarmSeverity.WARNING,
                message=_MSG[AlarmType.BURST_SUPPRESSION], confidence=e.confidence,
                channels=e.localization.channels, evidence=[e.code], is_critical=critical,
            ))

        for e in det.by_group("periodic"):
            if e.acns and e.acns.iic and not self._neonate:  # IIC: ACNS 2021 adult/child term
                cands.append(AlarmCandidate(
                    type=AlarmType.IIC, severity=AlarmSeverity.WARNING,
                    message=_MSG[AlarmType.IIC], confidence=e.confidence,
                    channels=e.localization.channels, evidence=[e.code], is_critical=True,
                ))
        return cands

    # -- fragment for verification (TZ §10) ------------------------------
    def _attach_fragment(self, alarm, analysis, det: DetectionResult, window_s: float) -> None:
        if self.out_dir is None:
            return
        try:
            montaged = MontageEngine(analysis).apply(self.cfg.montage(self.montage_name))
            frag_dir = self.out_dir / "fragments"
            path = frag_dir / f"{alarm.id}_{alarm.type.value}.png"
            plot_montage_with_events(montaged, det.events, path, window_s=(0.0, window_s))
            alarm.fragment_path = str(path)
        except Exception:  # a fragment failure must not drop the alarm
            alarm.fragment_path = None

    # -- summary ----------------------------------------------------------
    def _summary(self, source, alarms, mgr, latencies, n_windows, duration_s) -> MonitorSummary:
        rt = self.cfg.realtime
        hours = duration_s / 3600.0 if duration_s > 0 else 0.0
        per_hour = (mgr.n_raised / hours) if hours > 0 else 0.0
        lat = np.asarray(latencies) if latencies else np.asarray([0.0])
        merged = _merge(self._seizure_intervals)
        total_sz = _total(merged)
        burden = SeizureBurden(
            n_seizures=len(merged),
            total_seizure_time_s=round(total_sz, 1),
            recording_duration_s=round(duration_s, 1),
            seizure_fraction=round(min(1.0, total_sz / duration_s) if duration_s else 0.0, 4),
            seizures_per_hour=round(len(merged) / hours, 2) if hours > 0 else 0.0,
            longest_seizure_s=round(max((b - a for a, b in merged), default=0.0), 1),
            status_epilepticus_suspected=status_epilepticus(merged, self._neonate)["suspected"],
        )
        p95 = float(np.percentile(lat, 95))
        from ..layer1_ingest.electrodes import is_eeg_channel
        from ..pipeline.pipeline import MIN_EEG_CHANNELS

        n_eeg = sum(is_eeg_channel(n) for n in (self._names if self._names is not None else source.channel_names))
        warnings = [self._set_warning] if self._set_warning else []
        warnings += source.warnings() if hasattr(source, "warnings") else []
        sc = getattr(self, "selfcheck_status", None)
        if sc and sc["status"] != "ok":
            warnings.append(f"stream_{sc['status']}:{','.join(sc['kinds'])}" + (f"; channels: {','.join(sc['bad_channels'])}" if sc["bad_channels"] else "")
                            + ("; " + sc["note_ru"] if sc["note_ru"] else ""))
        if n_eeg < MIN_EEG_CHANNELS:
            warnings.append(f"insufficient_eeg_channels:{n_eeg}<{MIN_EEG_CHANNELS}: seizure/background "
                            "analysis not performed - absence of alarms does not mean absence of seizures")
        prob = self._ml.probability_trace(getattr(self, "_ml_name", "learned")) if self._ml is not None else None
        found = self._periodic.patterns() if self._periodic is not None else []
        return MonitorSummary(
            probability=prob,
            periodic=None if self._periodic is None else PeriodicSearch(
                searched_s=self._periodic.searched_s, n_patterns=len(found),
                patterns=[PeriodicPattern(code=e.code, t_start=e.t_start, t_end=e.t_end, frequency_hz=e.acns.frequency_hz, channels=e.localization.channels,
                                          lateralization=e.localization.lateralization,
                                          level={None: "sure", "unsure": "review"}.get(e.metadata.get("periodic_doubt"), "no_ecg"))
                          for e in sorted(found, key=lambda e: e.t_start)[-500:]]),
            seizure_detector=getattr(self, "_ml_name", None) or "threshold",
            warnings=warnings,
            notes=([STATUS_ALARM_NOTE] if n_eeg >= MIN_EEG_CHANNELS and not self._neonate else [])  # adult/child criteria
            + ([PERIODIC_NOTE] if self._periodic is not None else []),
            source=getattr(source, "source_name", "stream"),
            montage=self.montage_name,
            duration_s=round(duration_s, 1),
            n_windows=n_windows,
            window_s=rt.window_s,
            step_s=rt.step_s,
            alarms=alarms,
            n_alarms_raised=mgr.n_raised,
            n_alarms_suppressed=mgr.n_suppressed,
            alarms_per_hour=round(per_hour, 2),
            false_alarm_budget_per_hour=rt.max_false_alarms_per_hour,
            within_budget=per_hour <= rt.max_false_alarms_per_hour,
            seizure_burden=burden,
            latency_ms_mean=round(float(np.mean(lat)), 1),
            latency_ms_p95=round(p95, 1),
            realtime_feasible=p95 < rt.step_s * 1000.0,
        )


_PERIODIC_TYPES = (AlarmType.PERIODIC, AlarmType.PERIODIC_FAST, AlarmType.PULSE_UNVERIFIED)


def _periodic_candidate(e: Event) -> AlarmCandidate | None:
    """A mark of the detector of repeating shapes; weak ones ("unsure") give no alarm, they are in the summary."""
    doubt = e.metadata.get("periodic_doubt")
    if doubt == "unsure":
        return None
    kind = AlarmType.PULSE_UNVERIFIED if doubt else AlarmType.PERIODIC_FAST if e.acns.iic else AlarmType.PERIODIC
    return AlarmCandidate(type=kind, severity=AlarmSeverity.INFO if doubt else AlarmSeverity.WARNING, message=periodic_message(e), confidence=e.confidence,
                          channels=e.localization.channels, evidence=[e.code], is_critical=not doubt, span=(e.t_start, e.t_end))


def _merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    s = sorted(intervals)
    out = [s[0]]
    for a, b in s[1:]:
        la, lb = out[-1]
        if a <= lb:
            out[-1] = (la, max(lb, b))
        else:
            out.append((a, b))
    return out


def _total(intervals: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in intervals)
