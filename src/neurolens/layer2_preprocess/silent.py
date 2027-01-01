"""Electrodes that gave no signal (increment 222, docs/increment222_protocol.md): leave them out, or fill them from their neighbours."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..contracts.signal import UnifiedSignal


def leave_out(sig: UnifiedSignal, silent: Sequence[str]) -> UnifiedSignal:
    gone = set(silent)
    keep = [i for i, n in enumerate(sig.channel_names) if n not in gone]
    if len(keep) == len(sig.channel_names):
        return sig
    quality = sig.quality
    if len(quality.per_channel_sqi) == len(sig.channel_names):
        quality = quality.model_copy(update={"per_channel_sqi": [quality.per_channel_sqi[i] for i in keep]})
    return sig.model_copy(update={"signal": np.asarray(sig.signal)[keep], "channel_names": [sig.channel_names[i] for i in keep], "quality": quality})


def fill_silent(sig: UnifiedSignal, silent: Sequence[str]) -> UnifiedSignal:
    """The mean of the three nearest living electrodes; an electrode without a known place stays as it is."""
    from ..layer3_features.laplacian import _coords
    from ..layer3_features.regional import canonical

    xy, names = _coords(), [canonical(n) for n in sig.channel_names]
    gone = {canonical(n) for n in silent}
    living = [i for i, n in enumerate(names) if n in xy and n not in gone]
    todo = [i for i, n in enumerate(names) if n in gone and n in xy]
    if not todo or len(living) < 3:
        return sig
    x = np.array(sig.signal)
    for i in todo:
        d = [np.hypot(*(np.asarray(xy[names[j]]) - np.asarray(xy[names[i]]))) for j in living]
        x[i] = np.mean(np.asarray(sig.signal)[[living[k] for k in np.argsort(d, kind="stable")[:3]]], axis=0)
    return sig.model_copy(update={"signal": x})
