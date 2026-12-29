"""What the recording device has cut (increment 169): read from the signal, not from the file header."""
import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from neurolens.layer1_ingest.bandwidth import band_passport

FS = 256.0


def eeg_like(seconds=120, fs=FS, seed=0):
    """Noise with a spectrum falling like 1/f^2, the usual shape of a wide-band EEG."""
    n = int(seconds * fs)
    f = np.fft.rfftfreq(n, 1 / fs)
    x = np.fft.rfft(np.random.default_rng(seed).standard_normal((8, n)), axis=1) / np.maximum(f, .25)
    return np.fft.irfft(x, n, axis=1)


def cut(x, order, hz, kind, fs=FS):
    return sosfilt(butter(order, hz, kind, fs=fs, output="sos"), x, axis=1)


def test_a_wide_band_recording_has_nothing_to_report():
    got = band_passport(eeg_like(), FS)
    assert got["checked"] and got["flags"] == []


@pytest.mark.parametrize("order,hz,kind,flag", [(1, 1.6, "highpass", "slow_weak"), (2, 5.0, "highpass", "delta_cut"),
                                                (4, 30.0, "lowpass", "fast_weak"), (4, 15.0, "lowpass", "beta_cut")])
def test_each_cut_is_recognised(order, hz, kind, flag):
    assert flag in band_passport(cut(eeg_like(), order, hz, kind), FS)["flags"]


def test_a_strong_cut_is_not_called_more_than_it_is():
    got = band_passport(cut(eeg_like(), 1, 1.6, "highpass"), FS)["flags"]
    assert "delta_cut" not in got and "beta_cut" not in got


def test_a_dead_or_short_recording_is_not_judged():
    assert not band_passport(np.zeros((8, int(60 * FS))), FS)["checked"]
    assert not band_passport(eeg_like(10), FS)["checked"]


def test_a_low_sampling_rate_leaves_the_bands_it_cannot_hold():
    got = band_passport(eeg_like(fs=64.0), 64.0)
    assert got["checked"] and "fast_weak" not in got["flags"] and got["values"]["fast_weak"] is None


def pipeline_flags(x, **patient):
    from neurolens.contracts.signal import PatientInfo, UnifiedSignal
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.pipeline import Pipeline

    sig = UnifiedSignal(signal=x * (20.0 / x.std()), sampling_rate_hz=FS, channel_names=list(STANDARD_1020), patient=PatientInfo(**patient))
    return [f for f in Pipeline(provider_pref="deterministic", run_ica=False).analyze_signal(sig).result_json["recording"]["quality"]["flags"]
            if f.startswith("band_cut:")]


def test_the_analysis_notes_the_cut_of_the_recording_as_it_came():
    x = np.concatenate([eeg_like(60, seed=k) for k in range(3)])[:19]
    assert pipeline_flags(x, age_years=40) == []                           # our own 0.5-70 Hz filter is not reported
    assert pipeline_flags(cut(x, 2, 5.0, "highpass"), age_years=40) == ["band_cut:slow_weak,delta_cut"]
    assert pipeline_flags(cut(x, 2, 5.0, "highpass"), postmenstrual_age_weeks=39) == []      # newborns were not tested


def edf_file(path, x, prefilter):
    import pyedflib
    from neurolens.layer1_ingest.file_check import STANDARD_1020

    w = pyedflib.EdfWriter(str(path), 19, file_type=pyedflib.FILETYPE_EDFPLUS)
    w.setSignalHeaders([{"label": n, "dimension": "uV", "sample_frequency": int(FS), "physical_min": -500, "physical_max": 500, "digital_min": -32768,
                         "digital_max": 32767, "transducer": "", "prefilter": prefilter} for n in STANDARD_1020])
    w.writeSamples([row for row in np.clip(x, -500, 500)])
    w.close()
    return path


def filter_check(path):
    from neurolens.layer1_ingest.file_check import check_recording

    return next(c for c in check_recording(path).checks if c.name == "export_filters")


def test_the_file_check_reads_the_band_from_the_signal_not_only_the_header(tmp_path):
    x = np.concatenate([eeg_like(60, seed=k) for k in range(3)])[:19]
    x *= 20.0 / x.std()
    ok = filter_check(edf_file(tmp_path / "wide.edf", x, ""))
    assert ok.status == "ok" and "по сигналу полоса не урезана" in ok.message_ru
    silent = filter_check(edf_file(tmp_path / "cut.edf", cut(x, 4, 15.0, "lowpass"), ""))       # the header says nothing
    assert silent.status == "warning" and "выше 20 Гц" in silent.value and "выше 40" not in silent.value
    assert "заключение не будет выведено" in silent.message_ru
    wrong = filter_check(edf_file(tmp_path / "wrong.edf", x, "LP:30Hz"))                        # the header says more than was done
    assert wrong.status == "warning" and "по сигналу эти частоты на месте" in wrong.message_ru


def analysed(x, ica=False):
    from neurolens.contracts.signal import PatientInfo, UnifiedSignal
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.pipeline import Pipeline

    sig = UnifiedSignal(signal=x * (20.0 / x.std()), sampling_rate_hz=FS, channel_names=list(STANDARD_1020), patient=PatientInfo(age_years=40))
    return Pipeline(provider_pref="deterministic", run_ica=ica).analyze_signal(sig)


def test_a_strong_cut_leaves_no_conclusion_in_any_output():
    from neurolens.layer6_interpret.protocol import render_protocol

    x = np.concatenate([eeg_like(60, seed=k) for k in range(3)])[:19]
    out = analysed(cut(x, 4, 15.0, "lowpass"))
    rep = out.result_json["report"]
    assert rep["impression"]["ru"].startswith("Заключение не выведено") and "выше 20 Гц" in rep["impression"]["ru"]
    assert rep["impression"]["uz"].startswith("Xulosa chiqarilmadi") and rep["impression"]["en"].startswith("No conclusion")
    assert rep["escalation_reason"]["ru"] and rep["overall_confidence"]["label_ru"] == "низкая"
    assert not [s for s in rep["sections"] if s["key"] == "causal"]      # interpretations of the findings are conclusions too
    assert not [t for t in rep["reasoning_trace"] if t.startswith("Правило ")]
    text = render_protocol(out.report)
    assert "Заключение не выведено" in text and "Тяжёлое диффузное повреждение" not in text
    score = out.result_json["record_score"]
    assert score is None or score["withheld"] == "band_cut"


def test_a_wide_band_recording_keeps_its_conclusion():
    x = np.concatenate([eeg_like(180, seed=k) for k in range(3)])[:19]
    result = analysed(x).result_json
    assert not result["report"]["impression"]["ru"].startswith("Заключение не выведено")
    assert not (result["record_score"] or {}).get("withheld")


def test_an_alert_after_a_strong_cut_says_it_may_be_false():
    from neurolens.contracts.report import Bilingual, CriticalFinding
    from neurolens.pipeline.pipeline import _withhold_conclusion

    out = analysed(np.concatenate([eeg_like(60, seed=k) for k in range(3)])[:19])
    alert = CriticalFinding(code="burst_suppression", text=Bilingual(ru="Вспышка-подавление.", uz="Uz.", en="En."))
    report = out.report.model_copy(deep=True)
    report.critical_findings = [alert]
    _withhold_conclusion(report, None, ["beta_cut"])
    text = report.critical_findings[0].text
    assert text.ru.startswith("Вспышка-подавление.") and "может быть ложной" in text.ru and "проверьте по кривым" in text.ru
    assert text.uz.startswith("Uz.") and len(text.uz) > 20 and text.en.startswith("En.") and "may be false" in text.en
    assert len(report.critical_findings) == 1 and alert.text.ru == "Вспышка-подавление."       # kept, not changed in place


def test_stated_sedatives_reach_the_protocol_too():
    from neurolens.contracts.signal import ClinicalContext, PatientInfo, UnifiedSignal
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.layer6_interpret.protocol import render_protocol
    from neurolens.pipeline import Pipeline

    x = np.concatenate([eeg_like(60, seed=k) for k in range(3)])[:19]
    sig = UnifiedSignal(signal=x * (20.0 / x.std()), sampling_rate_hz=FS, channel_names=list(STANDARD_1020), patient=PatientInfo(age_years=40),
                        context=ClinicalContext(sedatives=["propofol"]))
    out = Pipeline(provider_pref="deterministic", run_ica=False).analyze_signal(sig)
    assert "Указаны седативные препараты" in render_protocol(out.report)
    assert "Указаны седативные препараты" not in render_protocol(analysed(x).report)


def test_the_sedative_line_is_added_to_a_review_reason_that_is_already_there():
    from neurolens.contracts.signal import ClinicalContext, PatientInfo, UnifiedSignal
    from neurolens.layer6_interpret.protocol import render_protocol
    from neurolens.pipeline import Pipeline

    x = np.concatenate([eeg_like(60, seed=k) for k in range(3)])[:2]
    sig = UnifiedSignal(signal=x * (20.0 / x.std()), sampling_rate_hz=FS, channel_names=["Fp1", "Fp2"], patient=PatientInfo(age_years=40),
                        context=ClinicalContext(sedatives=["propofol"]))          # two channels already ask for the doctor
    text = render_protocol(Pipeline(provider_pref="deterministic", run_ica=False).analyze_signal(sig).report)
    assert "скальповых ЭЭГ-отведений" in text and "Указаны седативные препараты" in text


def test_the_claimed_specificity_in_healthy_people_includes_the_worst_center_measured(configs):
    from neurolens.contracts.report import Bilingual
    from neurolens.pipeline.pipeline import _impression_with_validation

    text = _impression_with_validation(Bilingual(ru="Заключение.", uz="Xulosa.", en="Conclusion."), configs.impression, by_signal=True)
    for said in (text.ru, text.uz, text.en):        # increment 170: 16 of 20 awake healthy people of ds005620 were not called abnormal
        assert "0.80–1.00" in said
    fallback = _impression_with_validation(Bilingual(ru="Заключение.", uz="Xulosa.", en="Conclusion."), configs.impression)
    assert "0.95–1.00" in fallback.ru       # the other model on the same 20 recordings: 19 not called abnormal


def test_no_artifact_removal_step_runs_or_is_claimed_by_default():
    """Increment 171: the ICA step excluded no component, so it returned the signal unchanged and only said it had worked."""
    from neurolens.contracts.signal import PatientInfo, UnifiedSignal
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.pipeline import Pipeline

    x = np.concatenate([eeg_like(60, seed=k) for k in range(3)])[:19]
    sig = UnifiedSignal(signal=x * (20.0 / x.std()), sampling_rate_hz=FS, channel_names=list(STANDARD_1020), patient=PatientInfo(age_years=40))
    pipe = Pipeline(provider_pref="deterministic")
    assert pipe.run_ica is False
    assert not [f for f in pipe.analyze_signal(sig).result_json["recording"]["quality"]["flags"] if f.startswith("ica")]
