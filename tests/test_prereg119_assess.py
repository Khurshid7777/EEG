"""Synthetic tests of the increment-119 selection and assessment (no real data, no downloads)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_prereg119_delta_target as r  # noqa: E402
from test_prereg114_assess import gen  # noqa: E402


def test_zstar_sidak_k10():
    assert abs(r.ZSTAR - 2.800) < 2e-3 and r.K == 10


def test_stage_parsing_and_block_selection():
    hdr = "subject\tsession\tepoch_start_time_sec\t30-sec_epoch_sleep_stage\r\n"
    rows = ["1\ttask-rest_run-1\t0\tW", "1\ttask-rest_run-1\t30\tW (uncertain)", "1\ttask-rest_run-1\t60\tW", "1\ttask-rest_run-1\t90\tW",
            "1\ttask-rest_run-1\t120\t2", "1\ttask-rest_run-1\t150\t1", "1\ttask-rest_run-1\t180\t2", "1\ttask-rest_run-1\t210\t2",
            "1\ttask-sleep_run-1\t0\tW", "1\ttask-sleep_run-1\t30\tW"]
    st = r.parse_stages(hdr + "\r\n".join(rows))
    assert r.blocks(st["task-rest_run-1"], "W") == [60]                 # (0,30) rejected: uncertain label
    assert r.blocks(st["task-rest_run-1"], "2") == [180]                # (120,150) rejected: 150 is stage 1
    assert r.pick_pair(st) == ("task-rest_run-1", 60, 180)
    assert r.pick_pair({"task-sleep_run-1": {0: "W", 30: "W"}}) is None  # no later N2 block


def test_stage_layouts_three_columns_and_space_separator():
    st = r.parse_stages("session\tepoch_start_time_sec\t30-sec_epoch_sleep_stage\r\ntask-rest_run-1\t0\tW\r\ntask-rest_run-1\t30\tW\r\n"
                        "task-sleep_run-7\t810 2\r\ntask-sleep_run-7\t840\t2\r\n")
    assert st["task-rest_run-1"] == {0: "W", 30: "W"} and st["task-sleep_run-7"] == {810: "2", 840: "2"}
    assert "task-sleep_run-8" in r.RUNS


def test_assessment_synthetic():
    keys = r.DELTA
    def rows_delta(n, shift, kind):
        rng = np.random.default_rng(3)
        out = []
        for p in range(1, n + 1):
            cells = [{"region": k[0], "side": k[1], "band": k[2], "d_log10": float(rng.normal(0, 0.1) + shift)} for k in keys]
            out.append({"sub": p, "kind": kind, "variant": "s60", "cells": cells})
        return out
    cog = gen(29, 2, variant="s60")
    d148 = gen(60, 1, variant="s60")
    res = r.assess(cog, d148, rows_delta(15, 0.9, "SED"), rows_delta(15, 0.9, "SLEEP"))
    assert res["T3"]["ok"] and res["T4"]["ok"] and res["integrity_ds004148_s60"] == 0
    assert res["decision"] in {"delta_line_allowed", "coverage_only", "not_introduced"}


def test_brainvision_header_with_recorder_comment_section_parses(tmp_path):
    from neurolens.layer1_ingest.brainvision import parse_header
    p = tmp_path / "a.vhdr"
    p.write_text("Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\nDataFile=a.eeg\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
                 "NumberOfChannels=2\nSamplingInterval=200\n[Binary Infos]\nBinaryFormat=INT_16\n[Channel Infos]\nCh1=Fp1,,0.5,µV\nCh2=Fp2,,0.5,µV\n\n"
                 "[Comment]\n\nBrainVision Recorder\n#     Name      Phys. Chn.\n1     Fp1         1\n", encoding="utf-8")
    h = parse_header(p)
    assert h["n_channels"] == 2 and abs(h["fs"] - 5000) < 1e-6
