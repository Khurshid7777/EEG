"""Increment 172: what is outside the narrowed promise says so: the live monitor, sleep staging, newborns."""
import numpy as np

from test_bandwidth import FS, eeg_like
from test_sleep import _fake_sleep


def test_sleep_text_says_it_is_a_research_function():
    from neurolens.outputs.sleep_section import sleep_text

    t = sleep_text(_fake_sleep())
    assert t.ru.startswith("Исследовательская функция.") and t.uz.startswith("Tadqiqot funksiyasi.")


def test_the_live_page_says_the_monitor_is_a_research_function():
    from neurolens.realtime.live import LiveView

    live = LiveView(min_interval_s=0.0)
    rng = np.random.default_rng(0)
    live(rng.normal(0, 20, (10, 2000)), ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"], 100.0, 20.0, [])
    assert "исследовательская функция" in live.render(force=True)


def test_a_newborn_protocol_says_it_is_a_research_function():
    from neurolens.contracts.signal import PatientInfo, UnifiedSignal
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.layer6_interpret.protocol import render_protocol
    from neurolens.pipeline import Pipeline

    x = np.concatenate([eeg_like(60, seed=k) for k in range(3)])[:19]
    sig = UnifiedSignal(signal=x * (20.0 / x.std()), sampling_rate_hz=FS, channel_names=list(STANDARD_1020),
                        patient=PatientInfo(postmenstrual_age_weeks=40.0))
    text = render_protocol(Pipeline(provider_pref="deterministic").analyze_signal(sig).report)
    assert "Для новорождённых это исследовательская функция" in text and "около половины приступов" in text
