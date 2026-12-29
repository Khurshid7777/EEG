"""PHI deidentification (TZ §12).

Before a result leaves the core (returned to a client or sent to the cloud/LLM),
direct identifiers are removed. The recording is tagged with a stable, one-way
``subject_id`` (a salted hash of the source identifier) so records can be
correlated for serial comparison without exposing PHI. Clinical fields (age,
postmenstrual age, context) are retained — they are needed for interpretation
and are not directly identifying.
"""

from __future__ import annotations

import copy
import hashlib
import os
import re
from typing import Any

_SALT = os.environ.get("NEUROLENS_DEID_SALT", "neurolens")


def hash_identifier(value: str) -> str:
    """One-way, salted 16-hex-char subject id."""
    h = hashlib.sha256((_SALT + "|" + value).encode("utf-8")).hexdigest()
    return h[:16]


def deidentify_result(result: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return (deidentified_copy, subject_id).

    Removes ``recording.provenance.source_file`` and stamps a ``subject_id``.
    """
    out = copy.deepcopy(result)
    rec = out.get("recording", {}) or {}
    prov = rec.get("provenance", {}) or {}
    source = prov.get("source_file") or rec.get("source") or "unknown"
    subject_id = hash_identifier(str(source))

    if "source_file" in prov:
        prov["source_file"] = None
    rec["provenance"] = prov
    rec["subject_id"] = subject_id
    out["recording"] = rec
    out["subject_id"] = subject_id
    for holder in (rec.get("context"), (out.get("report") or {}).get("context")):
        if isinstance(holder, dict):
            holder.update(scrub_context(holder) or {})
    from ..layer3_features.procedures import classify          # texts typed into the recording may hold a name: only their meaning stays

    for m in rec.get("markers") or []:
        text = str(m.get("text") or "")
        kind = classify(text)
        m["text"] = text if text.startswith("boundary (") else kind[0] if kind else "[текст метки скрыт]"
    if isinstance(out.get("procedures"), dict) and out["procedures"].get("unrecognized_examples"):
        out["procedures"]["unrecognized_examples"] = []
    for row in (out.get("clinico_eeg") or {}).get("rows") or []:     # copies of the symptom text
        if row.get("symptom"):
            row["symptom"] = scrub_text(row["symptom"])
    return out, subject_id


# -- free text (increment 133) ------------------------------------------------------------------------------------------
# Free-text fields of the clinical context may carry identifiers typed by a user.  Names cannot be removed reliably by pattern, so the
# defence is two-fold: (1) obvious machine-readable identifiers are masked here (phones / long digit strings, e-mails, dates);
# (2) free text is NOT sent to an external language-model service unless the operator opts in (NEUROLENS_LLM_FREE_TEXT=1).
FREE_TEXT_FIELDS = ("clinical_question",)
FREE_TEXT_LISTS = ("symptoms",)
_PATTERNS = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[e-mail]"),
             (re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b"), "[дата]"),
             (re.compile(r"(?<!\d)\+?\d[\d\s().-]{6,}\d(?!\d)"), "[номер]")]


def scrub_text(text: str | None) -> str | None:
    """Mask e-mails, dates and phone-like / long digit strings in a free-text field (names are NOT removed: see the module note)."""
    if not text:
        return text
    for rx, rep in _PATTERNS:
        text = rx.sub(rep, text)
    return text


def free_text_to_cloud_allowed() -> bool:
    return os.environ.get("NEUROLENS_LLM_FREE_TEXT", "0") == "1"


def salt_is_default() -> bool:
    return "NEUROLENS_DEID_SALT" not in os.environ


SALT_WARNING = ("NEUROLENS_DEID_SALT не задан: используется соль по умолчанию, псевдонимы subject_id предсказуемы и "
                "могут быть подобраны перебором. Задайте собственную секретную соль. / NEUROLENS_DEID_SALT o'rnatilmagan: "
                "standart tuz ishlatilmoqda.")


def warn_if_default_salt(stacklevel: int = 2) -> bool:
    """Emit a warning (once per call site) when the default salt is in use; returns True if it was default."""
    if salt_is_default():
        import warnings

        warnings.warn(SALT_WARNING, RuntimeWarning, stacklevel=stacklevel)
        return True
    return False


def scrub_context(ctx: dict[str, Any] | None, for_cloud: bool = False) -> dict[str, Any] | None:
    """Copy of a clinical-context dict with free text masked; for a cloud service the free text is dropped unless the operator opted in."""
    if ctx is None:
        return None
    out = dict(ctx)
    drop = for_cloud and not free_text_to_cloud_allowed()
    for k in FREE_TEXT_FIELDS:
        if out.get(k):
            out[k] = "[свободный текст не передаётся во внешний сервис]" if drop else scrub_text(out[k])
    for k in FREE_TEXT_LISTS:
        if out.get(k):
            out[k] = [] if drop else [scrub_text(x) if isinstance(x, str) else x for x in out[k]]
    if out.get("prior_eeg_id"):
        out["prior_eeg_id"] = hash_identifier(str(out["prior_eeg_id"]))   # an external identifier -> stable pseudonym
    return out
