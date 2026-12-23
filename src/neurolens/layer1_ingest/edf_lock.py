"""One EDF file at a time: pyedflib keeps its open files in shared C state and is not thread-safe.

Two recordings read at the same moment (two requests to the API, a thread pool) returned each other's samples
without any error, i.e. the EEG of one patient could enter the report of another (D202)."""

from __future__ import annotations

import threading
from functools import wraps

EDF_LOCK = threading.RLock()


def one_edf_at_a_time(fn):
    @wraps(fn)
    def alone(*args, **kwargs):
        with EDF_LOCK:
            return fn(*args, **kwargs)

    return alone
