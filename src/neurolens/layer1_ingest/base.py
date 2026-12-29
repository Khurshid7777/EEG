"""Ingestor interface — the Layer-1 contract (TZ §4)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path

from ..contracts.signal import ClinicalContext, PatientInfo, UnifiedSignal


class Ingestor(ABC):
    """Reads a source into a :class:`UnifiedSignal`.

    Implementations normalize channel names, detect the electrode system,
    preserve the reference, and convert to microvolts.
    """

    #: file extensions this ingestor handles (lowercase, with dot)
    extensions: tuple[str, ...] = ()
    #: human-readable name / TZ source tag
    source_name: str = "unknown"

    @abstractmethod
    def read(
        self,
        path: str | Path,
        *,
        patient: PatientInfo | None = None,
        context: ClinicalContext | None = None,
    ) -> UnifiedSignal:
        """Read ``path`` and return a normalized :class:`UnifiedSignal`."""

    def can_read(self, path: str | Path) -> bool:
        return Path(path).suffix.lower() in self.extensions


class DigitizedInputError(ValueError):
    """A recording digitised from an image is for viewing only: markers and conclusions are blocked (increment 135, D175)."""


def require_digital(sig) -> None:
    """Raise :class:`DigitizedInputError` if ``sig`` was digitised from an image (provenance.digitized)."""
    if getattr(getattr(sig, "provenance", None), "digitized", False):
        raise DigitizedInputError(
            "Запись оцифрована с изображения: только для просмотра; анализ, пометки и заключение заблокированы "
            "(пороги подобраны на цифровых записях). / Tasvirdan raqamlashtirilgan yozuv: faqat ko'rish uchun, tahlil bloklangan.")


def recording_pauses(markers) -> list[dict]:
    """Joins of a recording made in parts: place in the joined signal and length of the pause (None when the file does not say)."""
    out = []
    for m in markers:
        if m.text.startswith("boundary"):
            gap = re.search(r"paused ([\d.]+) s", m.text)
            out.append({"at_s": round(m.onset_s, 2), "gap_s": float(gap.group(1)) if gap else None})
    return out
