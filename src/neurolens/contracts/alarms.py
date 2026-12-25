"""Real-time alarm contracts (TZ §2 cEEG sub-mode, §10, §16).

An alarm is a near-real-time, sensitivity-prioritized notification raised by the
streaming monitor. Every alarm carries an EEG fragment reference for physician
verification, and the monitor tracks false-alarms/hour to avoid alarm fatigue.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from .events import SeizureBurden
from .report import Bilingual


class AlarmType(str, Enum):
    SEIZURE = "seizure"
    STATUS_EPILEPTICUS = "status_epilepticus"
    IIC = "iic"  # ictal-interictal continuum pattern needing attention
    BURST_SUPPRESSION = "burst_suppression"
    SUPPRESSION = "suppression"
    # increment 161, detector of repeating shapes (realtime/periodic_stream.py):
    PERIODIC = "periodic_discharges"          # at any rate
    PERIODIC_FAST = "periodic_fast"           # at the rates of the ictal-interictal continuum
    PULSE_UNVERIFIED = "pulse_unverified"     # taken for the pulse, no readable ECG channel to check it


class AlarmSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Alarm(BaseModel):
    """A single near-real-time alarm (TZ §2, §10)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: AlarmType
    severity: AlarmSeverity
    message: Bilingual
    t_start: float = Field(ge=0, description="Stream time (s) of the alarm window start.")
    t_end: float = Field(ge=0)
    channels: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    evidence: list[str] = Field(default_factory=list, description="Feature/event grounding refs.")
    window_index: int = Field(ge=0)
    latency_ms: float = Field(ge=0, description="Processing latency for the triggering window.")
    fragment_path: Optional[str] = Field(
        default=None, description="Path to the EEG fragment (PNG) for verification (TZ §10)."
    )
    is_critical_finding: bool = Field(
        default=False, description="Hard-safety finding — never suppressed by FA/h control."
    )


class ProbabilityTrace(BaseModel):
    """Smoothed output of the learned seizure model per time bin (increment 142): a review aid, not a calibrated risk."""

    model_config = ConfigDict(extra="forbid")

    detector: str
    threshold: float
    min_epochs: int
    smooth_epochs: int
    n_epochs: int = Field(ge=0, description="Epochs scored by the model.")
    bin_s: float = Field(gt=0)
    t0: float = Field(ge=0, description="Stream time (s) of the first bin start.")
    p_max: list[float] = Field(default_factory=list, description="Maximum smoothed probability per bin.")
    p_mean: list[float] = Field(default_factory=list)
    note: str = "uncalibrated smoothed model output; not a seizure risk"


class PeriodicPattern(BaseModel):
    """A stretch of periodic discharges found by the monitor (increment 161)."""

    model_config = ConfigDict(extra="forbid")

    code: str
    t_start: float = Field(ge=0)
    t_end: float = Field(ge=0)
    frequency_hz: float
    lateralization: str
    channels: list[str] = Field(default_factory=list)
    level: str = Field(description="'sure' (alarm), 'review' (weak, no alarm), 'no_ecg' (taken for the pulse, not checked).")


class PeriodicSearch(BaseModel):
    """What the detector of repeating shapes did during the run."""

    model_config = ConfigDict(extra="forbid")

    searched_s: float = Field(ge=0, description="Stream time that was searched; 0 until the first five minutes are there.")
    patterns: list[PeriodicPattern] = Field(default_factory=list)
    n_patterns: int = Field(default=0, ge=0, description="All of them; the list keeps the last 500.")


class MonitorSummary(BaseModel):
    """Session summary of a streaming cEEG run (TZ §16 budgets)."""

    model_config = ConfigDict(extra="forbid")

    source: str
    montage: str
    duration_s: float
    n_windows: int
    window_s: float
    step_s: float
    alarms: list[Alarm] = Field(default_factory=list)
    n_alarms_raised: int = 0
    n_alarms_suppressed: int = 0
    alarms_per_hour: float = 0.0
    false_alarm_budget_per_hour: float = 0.0
    within_budget: bool = True
    seizure_burden: Optional[SeizureBurden] = None
    latency_ms_mean: float = 0.0
    latency_ms_p95: float = 0.0
    realtime_feasible: bool = True  # per-window latency << step
    probability: Optional[ProbabilityTrace] = None  # increment 142 (learned detector only)
    periodic: Optional[PeriodicSearch] = None  # increment 161; None: the first detector was used (30 s windows)
    seizure_detector: str = "threshold"  # "threshold" or the learned model file used
    warnings: list[str] = Field(default_factory=list)  # e.g. too few EEG channels analysed
    notes: list[Bilingual] = Field(default_factory=list)  # standing limits, e.g. of the status alarm (D89)
