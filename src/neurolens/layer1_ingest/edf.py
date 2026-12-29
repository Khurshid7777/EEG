"""EDF/EDF+ ingestor (TZ §4). Mandatory MVP input format.

Uses ``pyedflib`` (lightweight) to read samples and header, then normalizes
channel names, detects the electrode system, and builds a ``UnifiedSignal``
in microvolts. Channels with differing sample rates are resampled to the
maximum rate via linear interpolation (adequate for the skeleton; MNE-grade
resampling is a v2 option).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pyedflib

from ..contracts.signal import (
    ClinicalContext,
    ElectrodeSystem,
    Marker,
    PatientInfo,
    Provenance,
    UnifiedSignal,
)
from .base import Ingestor
from .bipolar import is_bipolar_recording, parse_bipolar_label, reconstruct_average_reference
from .edf_lock import one_edf_at_a_time
from .electrodes import cz_is_reference, detect_electrode_system, clean_label, header_text, is_eeg_channel, normalize_channel_name

# EDF physical-dimension strings -> multiplier to microvolts.
_UNIT_TO_UV = {
    "uv": 1.0,
    "µv": 1.0,
    "μv": 1.0,
    "mv": 1e3,
    "v": 1e6,
    "nv": 1e-3,
    "uvolt": 1.0, "microv": 1.0, "mkv": 1.0,
    "мкв": 1.0, "мв": 1e3, "в": 1e6, "нв": 1e-3,
}


def _to_microvolts(data: np.ndarray, dimension: str) -> np.ndarray:
    return data * _UNIT_TO_UV.get(unit_key(dimension), 1.0)


def unit_key(dimension: str) -> str:
    return header_text(dimension).strip().lower()


def unit_known(dimension: str) -> bool:
    """An unknown unit is taken for microvolts; the file check says so (increment 174)."""
    return unit_key(dimension) in _UNIT_TO_UV


class EdfIngestor(Ingestor):
    extensions = (".edf", ".bdf")
    source_name = "edf"

    @one_edf_at_a_time
    def read(
        self,
        path: str | Path,
        *,
        patient: PatientInfo | None = None,
        context: ClinicalContext | None = None,
        include: Callable[[str], bool] | None = None,
    ) -> UnifiedSignal:
        """``include``: optional filter on the normalised channel name; channels it rejects are never read
        (an 80-channel polysomnogram with 25 slow channels resampled to the EEG rate needs ~10x the memory of
        its EEG). Default: all channels, as before."""
        path = Path(path)
        # pyedflib rejects e.g. EDF+ headers without the annotation signal (Helsinki
        # eeg50.edf) or a record count beyond the data (CAP brux1.edf): plain EDF then
        reader = open_edf(path)
        try:
            n = reader.signals_in_file
            labels = [clean_label(lb) for lb in reader.getSignalLabels()]
            sample_rates = [reader.getSampleFrequency(i) for i in range(n)]
            dims = [reader.getPhysicalDimension(i) for i in range(n)]
            strip_cz = cz_is_reference(labels)
            keep = [i for i in range(n)
                    if include is None or include(normalize_channel_name(labels[i], strip_cz=strip_cz))]
            if not keep:
                raise ValueError("EDF: the channel filter rejected every channel")
            target_fs = float(max(sample_rates[i] for i in keep))
            channel_names: list[str] = []
            channels: list[np.ndarray] = []
            for i in keep:
                raw = reader.readSignal(i)
                sig_uv = _to_microvolts(np.asarray(raw, dtype=np.float64), dims[i])
                if sample_rates[i] != target_fs:
                    sig_uv = _resample_linear(sig_uv, sample_rates[i], target_fs)
                channels.append(sig_uv.astype(np.float32))
                channel_names.append(normalize_channel_name(labels[i], strip_cz=strip_cz))

            n_samples = min(len(c) for c in channels)
            signal = np.stack([c[:n_samples] for c in channels], axis=0)
            flags: list[str] = []
            reference = _guess_reference(labels)

            labels = [labels[i] for i in keep]      # aligned with the rows of ``signal``
            if is_bipolar_recording(labels):
                signal, channel_names, flags = _from_bipolar(signal, labels)
                reference = "average_from_bipolar"

            electrode_system = detect_electrode_system(channel_names)
            markers = _markers(reader)
            digitized = _is_digitized(reader)
        finally:
            reader.close()

        out = UnifiedSignal(
            signal=signal,
            sampling_rate_hz=target_fs,
            channel_names=channel_names,
            electrode_system=electrode_system,
            reference=reference,
            source=self.source_name,
            patient=patient or PatientInfo(),
            context=context or ClinicalContext(),
            provenance=Provenance(
                digitized=digitized, confidence=0.5 if digitized else 1.0, source_file=path.name,
                pipeline_version="0.1.0",
            ),
            markers=markers,
        )
        out.quality.flags.extend(flags)
        return out


def _is_digitized(reader) -> bool:
    """True for files written by ``neurolens digitize`` (equipment / prefilter tag, increment 135)."""
    try:
        if "digitized-from-image" in str(reader.getEquipment()).lower():
            return True
    except Exception:  # noqa: BLE001 - the fallback reader has no equipment field
        pass
    try:
        return any("digitized" in str(reader.getPrefilter(i)).lower() for i in range(reader.signals_in_file))
    except Exception:  # noqa: BLE001
        return False


def _markers(reader) -> list[Marker]:
    """EDF+ annotations as markers (none for plain EDF or the fallback reader)."""
    try:
        on, dur, txt = reader.readAnnotations()
    except Exception:  # noqa: BLE001 - annotations are optional
        return []
    pauses = [Marker(onset_s=t, text=f"boundary (recording paused {gap:g} s)") for t, gap in getattr(reader, "pauses", list)()]
    return pauses + [Marker(onset_s=float(o), duration_s=max(0.0, float(d)) if d == d else 0.0, text=str(t).strip())
                     for o, d, t in zip(on, dur, txt) if str(t).strip()]


def open_edf(path: str | Path):
    """pyedflib reader, or :class:`PlainEdfReader` when pyedflib rejects the file
    (non-compliant EDF+ header, or a header record count larger than the data)."""
    try:
        return pyedflib.EdfReader(str(path))
    except OSError:
        return PlainEdfReader(path)


class PlainEdfReader:
    """Minimal EDF/BDF reader (header + 16- or 24-bit data records), used only when pyedflib
    rejects a file whose samples are standard EDF but whose header is not strictly
    compliant, or whose records are not contiguous (EDF+D). Same subset of the pyedflib
    API as used above; annotation signals are skipped."""

    def __init__(self, path: str | Path):
        raw = Path(path).read_bytes()
        hdr_bytes = int(raw[184:192].decode("ascii").strip())
        n_records = int(raw[236:244].decode("ascii").strip())
        ns = int(raw[252:256].decode("ascii").strip())

        def field(offset: int, width: int) -> list[str]:
            base = 256 + offset * ns
            return [raw[base + i * width: base + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]

        # per-signal fields, each stored for all signals in turn (byte widths:
        # label 16, transducer 80, dimension 8, pmin/pmax/dmin/dmax 8, prefilter 80, samples 8)
        labels, dims = field(0, 16), field(96, 8)
        number = lambda s: float(s.replace(",", "."))  # noqa: E731 - some devices write a decimal comma
        pmin, pmax = [number(x) for x in field(104, 8)], [number(x) for x in field(112, 8)]
        dmin, dmax = [number(x) for x in field(120, 8)], [number(x) for x in field(128, 8)]
        nsamp = [int(x) for x in field(216, 8)]
        duration = number(raw[244:252].decode("ascii").strip() or "1")
        rec_len = sum(nsamp)
        width = 3 if raw[:1] == b"\xff" else 2                  # BDF keeps 24-bit samples
        avail = (len(raw) - hdr_bytes) // (width * rec_len)
        n_records = avail if n_records < 0 else min(n_records, avail)
        data = np.frombuffer(raw, dtype="u1", count=n_records * rec_len * width, offset=hdr_bytes).reshape(n_records, rec_len * width)

        def samples(i: int) -> np.ndarray:
            b = data[:, starts[i] * width:starts[i + 1] * width]
            if width == 2:
                return np.ascontiguousarray(b).view("<i2").reshape(-1).astype(np.float64)
            b = b.reshape(-1, 3).astype(np.int32)
            return (b[:, 0] | b[:, 1] << 8 | (b[:, 2] ^ 0x80) - 0x80 << 16).astype(np.float64)

        notes = ("EDF Annotations", "BDF Annotations")
        keep = [i for i in range(ns) if labels[i] not in notes]
        starts = np.concatenate([[0], np.cumsum(nsamp)])
        self._labels = [labels[i] for i in keep]
        self._dims = [dims[i] for i in keep]
        self._fs = [nsamp[i] / duration for i in keep]
        self._signals = []
        for i in keep:
            dig = samples(i)
            gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
            self._signals.append((dig - dmin[i]) * gain + pmin[i])
        self.signals_in_file = len(keep)
        self.truncated_records = max(0, int(raw[236:244].decode("ascii").strip()) - n_records)
        # EDF+ time-stamped annotation lists: the first TAL of every data record holds
        # the record's onset (needed for EDF+D files, whose records are not contiguous)
        self.record_onsets: list[float] = []
        self._annotations: list[tuple[float, float, str]] = []
        for i in range(ns):
            if labels[i] not in notes:
                continue
            block = data[:, starts[i] * width:starts[i + 1] * width]
            for r in range(n_records):
                onset, anns = parse_tal_record(block[r].tobytes())
                if onset is not None and len(self.record_onsets) < n_records:
                    self.record_onsets.append(onset)
                self._annotations.extend(anns)
        self.record_duration_s = duration
        self._start = (raw[168:176].decode("ascii"), raw[176:184].decode("ascii"))

    def getStartdatetime(self):
        from datetime import datetime

        d, t = self._start
        day, month, year = (int(x) for x in d.split("."))
        hh, mm, ss = (int(x) for x in t.split("."))
        return datetime(2000 + year if year < 85 else 1900 + year, month, day, hh, mm, ss)

    def getSampleFrequencies(self):
        return list(self._fs)

    def getSignalLabels(self) -> list[str]:
        return list(self._labels)

    def getSampleFrequency(self, i: int) -> float:
        return self._fs[i]

    def getPhysicalDimension(self, i: int) -> str:
        return self._dims[i]

    def readSignal(self, i: int) -> np.ndarray:
        return self._signals[i]

    def readAnnotations(self):
        """(onsets, durations, texts) like pyedflib (timekeeping TALs excluded)."""
        a = sorted(self._annotations)
        if self.is_discontinuous():                    # clock time -> place in the signal, whose records follow each other
            o, d = np.array(self.record_onsets), self.record_duration_s
            at = lambda t: (k := max(0, int(np.searchsorted(o, t + 1e-6, side="right")) - 1)) * d + min(max(0.0, t - o[k]), d) + o[0]  # noqa: E731
            a = [(at(t), dur, text) for t, dur, text in a]
        return (np.array([x[0] for x in a]), np.array([x[1] for x in a]), [x[2] for x in a])

    def is_discontinuous(self, tol_s: float = 1e-3) -> bool:
        o = self.record_onsets
        return any(abs(o[k + 1] - o[k] - self.record_duration_s) > tol_s for k in range(len(o) - 1))

    def pauses(self, tol_s: float = 1e-3) -> list[tuple[float, float]]:
        """(place in the joined signal, length of the pause), seconds."""
        o, d = self.record_onsets, self.record_duration_s
        return [((k + 1) * d, round(o[k + 1] - o[k] - d, 3)) for k in range(len(o) - 1) if abs(o[k + 1] - o[k] - d) > tol_s]

    def close(self) -> None:
        self._signals = []


def parse_tal_record(b: bytes) -> tuple[Optional[float], list[tuple[float, float, str]]]:
    """Parse one data record of an 'EDF Annotations' signal (EDF+ spec, TAL syntax
    ``+onset[\x15duration]\x14text\x14...\x14\x00``). Returns the record's timekeeping
    onset and the real annotations."""
    record_onset: Optional[float] = None
    out: list[tuple[float, float, str]] = []
    for tal in b.split(b"\x00"):
        if not tal or tal[:1] not in (b"+", b"-"):
            continue
        parts = tal.split(b"\x14")
        head = parts[0].split(b"\x15")
        try:
            onset = float(head[0])
            dur = float(head[1]) if len(head) > 1 and head[1] else 0.0
        except ValueError:
            continue
        texts = [t.decode("latin-1").strip() for t in parts[1:] if t.strip()]
        if not texts:
            if record_onset is None:
                record_onset = onset
            continue
        if record_onset is None and len(parts) > 1 and parts[1] == b"":
            record_onset = onset
        out.extend((onset, dur, t) for t in texts)
    return record_onset, out


def _from_bipolar(
    data: np.ndarray, labels: list[str]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Bipolar-only archive -> average reference + passthrough of non-EEG channels."""
    rec = reconstruct_average_reference(data, labels)
    rows = [rec.data]
    names = list(rec.electrodes)
    for i, lb in enumerate(labels):
        if parse_bipolar_label(lb):
            continue
        name = normalize_channel_name(lb)
        # keep auxiliary physiologic channels (ECG...) — dummy/unknown ones are dropped
        if name == "ECG" and not is_eeg_channel(name) and name not in names:
            rows.append(data[i : i + 1].astype(np.float32))
            names.append(name)
    flags = [f"reconstructed_from_bipolar:{len(rec.used_derivations)}_derivations"]
    if rec.dropped_electrodes:
        flags.append(f"bipolar_unreferenced_dropped:{','.join(rec.dropped_electrodes)}")
    if rec.residual_rms_uv > 1.0:
        flags.append(f"bipolar_inconsistency_rms_uv:{rec.residual_rms_uv:.1f}")
    return np.vstack(rows).astype(np.float32), names, flags


def _resample_linear(sig: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if fs_in == fs_out:
        return sig
    n_out = int(round(len(sig) * fs_out / fs_in))
    x_old = np.linspace(0.0, 1.0, num=len(sig), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, sig)


def _guess_reference(labels: list[str]) -> str:
    joined = " ".join(labels).lower()
    if "-ref" in joined or "ref" in joined:
        return "unknown_ref"
    if "-le" in joined or "linked" in joined:
        return "linked_ears"
    if "-avg" in joined or "average" in joined:
        return "average"
    return "unknown"
