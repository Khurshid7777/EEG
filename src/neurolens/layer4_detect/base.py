"""Detector interface and bilingual label catalog (TZ §7)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..contracts.config import Thresholds
from ..contracts.events import Event
from ..contracts.signal import UnifiedSignal
from ..layer3_features.feature_set import FeatureSet
from ..layer2_preprocess.artifacts import ArtifactReport

# Canonical RU/UZ labels per event code (single source; used by all detectors).
LABELS: dict[str, tuple[str, str]] = {
    "diffuse_slowing": ("Диффузное замедление фоновой активности", "Fon faolligining diffuz sekinlashuvi"),
    "focal_slowing": ("Очаговое замедление / асимметрия", "O‘choqli sekinlashuv / assimetriya"),
    "ictal_rhythm": ("Иктальный ритмический паттерн (судорожная активность)", "Iktal ritmik pattern (tutqanoq faolligi)"),
    "ictal_ml": ("Судорожная активность (обученный детектор)", "Tutqanoq faolligi (o‘qitilgan detektor)"),
    "spike": ("Эпилептиформный разряд (спайк/острая волна)", "Epileptiform razryad (spike/o‘tkir to‘lqin)"),
    "ecg_artifact": ("ЭКГ-артефакт", "EKG artefakti"),
    "burst_suppression": ("Паттерн «вспышка-подавление»", "“Portlash-bostirish” patterni"),
    "triphasic_waves": ("Трифазные волны", "Uch fazali to‘lqinlar"),
    "drowsiness_slowing": ("Замедление при сонливости (физиологическое)", "Uyquchanlikdagi sekinlashuv (fiziologik)"),
    # ACNS periodic / rhythmic patterns (§7.4)
    "gpds": ("Генерализованные периодические разряды (GPDs)", "Umumlashgan davriy razryadlar (GPDs)"),
    "lpds": ("Латерализованные периодические разряды (LPDs)", "Lateralizatsiyalangan davriy razryadlar (LPDs)"),
    "bipds": ("Билатеральные независимые периодические разряды (BIPDs)", "Ikki tomonlama mustaqil davriy razryadlar (BIPDs)"),
    "grda": ("Генерализованная ритмическая дельта (GRDA)", "Umumlashgan ritmik delta (GRDA)"),
    "lrda": ("Латерализованная ритмическая дельта (LRDA)", "Lateralizatsiyalangan ritmik delta (LRDA)"),
    # Special patterns (§7.6)
    "firda": ("Лобная интермиттирующая ритмическая дельта (FIRDA)", "Peshona intermittent ritmik delta (FIRDA)"),
    "extreme_delta_brush": ("Extreme delta brush", "Extreme delta brush"),
    # Benign variant (§8.2)
    "wicket": ("Викет-спайки (доброкачественный вариант)", "Wicket-spike (xavfsiz variant)"),
    # Neonatal (§1, §6)
    "neonatal_background": ("Неонатальный фон (aEEG)", "Neonatal fon (aEEG)"),
    "neonatal_burst_suppression": ("Неонатальная вспышка-подавление", "Neonatal portlash-bostirish"),
    "neonatal_inactive": ("Неонатальная неактивная кривая (изоэлектрия)", "Neonatal faolsiz egri (izoelektrik)"),
}

# English names for the case page (ACNS terminology); a detector sets Event.label_en only when it adds a detail
LABELS_EN: dict[str, str] = {
    "diffuse_slowing": "Diffuse background slowing",
    "focal_slowing": "Focal slowing / asymmetry",
    "ictal_rhythm": "Ictal rhythmic pattern (seizure activity)",
    "ictal_ml": "Seizure activity (trained detector)",
    "spike": "Epileptiform discharge (spike/sharp wave)",
    "ecg_artifact": "ECG artifact",
    "burst_suppression": "Burst-suppression pattern",
    "triphasic_waves": "Triphasic waves",
    "drowsiness_slowing": "Slowing with drowsiness (physiologic)",
    "gpds": "Generalized periodic discharges (GPDs)",
    "lpds": "Lateralized periodic discharges (LPDs)",
    "bipds": "Bilateral independent periodic discharges (BIPDs)",
    "grda": "Generalized rhythmic delta activity (GRDA)",
    "lrda": "Lateralized rhythmic delta activity (LRDA)",
    "firda": "Frontal intermittent rhythmic delta activity (FIRDA)",
    "extreme_delta_brush": "Extreme delta brush",
    "wicket": "Wicket spikes (benign variant)",
    "neonatal_background": "Neonatal background (aEEG)",
    "neonatal_burst_suppression": "Neonatal burst suppression",
    "neonatal_inactive": "Neonatal inactive trace (isoelectric)",
}


class Detector(ABC):
    """Detects one family of events from signal + Layer-3 features."""

    code: str = "detector"
    group: str = "background"

    @abstractmethod
    def detect(
        self,
        sig: UnifiedSignal,
        features: FeatureSet,
        thresholds: Thresholds,
        artifacts: ArtifactReport | None = None,
    ) -> list[Event]:
        ...

    def labels(self, code: str) -> tuple[str, str]:
        return LABELS.get(code, (code, code))
