"""pyedflib is not thread-safe: files read at the same moment returned each other's samples, without an error (D202)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyedflib

from neurolens.layer1_ingest.edf import EdfIngestor
from neurolens.layer1_ingest.file_check import STANDARD_1020, check_recording
from neurolens.outputs.export_events import write_events_edf


def _file(path, level):
    w = pyedflib.EdfWriter(str(path), 19, file_type=pyedflib.FILETYPE_EDFPLUS)
    w.setSignalHeaders([{"label": n, "dimension": "uV", "sample_frequency": 200, "physical_min": -500, "physical_max": 500, "digital_min": -32768,
                         "digital_max": 32767, "transducer": "", "prefilter": ""} for n in STANDARD_1020])
    w.writeSamples([np.full(200 * 240, level) for _ in STANDARD_1020])
    w.close()
    return path


def test_recordings_read_at_the_same_time_are_not_mixed(tmp_path):
    files = {10.0 * (k + 1): _file(tmp_path / f"{k}.edf", 10.0 * (k + 1)) for k in range(6)}

    def job(i):
        level, path = list(files.items())[i % 6]
        if i % 5 == 0:
            check_recording(path)
        if i % 7 == 0:
            write_events_edf({"events": []}, 60.0, tmp_path / f"events{i}.edf")
        return bool(np.allclose(EdfIngestor().read(path).signal, level, atol=0.1))

    with ThreadPoolExecutor(6) as ex:
        assert sum(not ok for ok in ex.map(job, range(240))) == 0
