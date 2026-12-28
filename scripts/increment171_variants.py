"""Increment 171 (halves, no eye-artefact step, the other set converted the same way). docs/preregistration_increment171.md
    python scripts/increment171_variants.py WORK      WORK holds pick.json (scripts/assess_bandwidth.py pick)"""
import json, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
D = ROOT / 'data/openneuro/ds005620_200hz'; S = Path(sys.argv[1])

def one(job):
    from scipy.signal import resample_poly
    from assess_sedation import ages
    from assess_bandwidth import load
    from neurolens.contracts.signal import PatientInfo, UnifiedSignal
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.layer1_ingest.electrodes import normalize_channel_name
    from neurolens.layer5_reasoning import record_signal as rs
    from neurolens.pipeline import Pipeline
    variant, key = job
    seen = {}
    real = rs.RecordSignalModel.probability
    def spy(self, summary_p, feats, age):
        p = real(self, summary_p, feats, age)
        seen.update(summary_p=summary_p, z=self._scaled(summary_p, feats, age).tolist(), age=age, links=np.asarray(feats["links"]).tolist(),
                    spectrum=np.asarray(feats["spectrum"]).tolist())
        return p
    rs.RecordSignalModel.probability = spy
    if isinstance(key, dict):                                   # ds003775, converted the way ds005620 was
        sig = load(key)
        names = [normalize_channel_name(c) for c in sig.channel_names]
        x = resample_poly(np.asarray(sig.signal, float)[[names.index(c) for c in STANDARD_1020]], 200, int(round(sig.sampling_rate_hz)), axis=1)
        sig = UnifiedSignal(signal=x.astype(np.float32).astype(float), sampling_rate_hz=200, channel_names=list(STANDARD_1020),
                            patient=PatientInfo(age_years=key["age"]))
        key = key["id"]
    else:
        x = np.load(D / f'{key}_awake.npz')["x"].astype(float)
        half = x.shape[1] // 2
        x = x[:, :half] if variant == 'first_half' else x[:, half:] if variant == 'second_half' else x
        sig = UnifiedSignal(signal=x, sampling_rate_hz=200, channel_names=list(STANDARD_1020), patient=PatientInfo(age_years=ages(D).get(int(key), 25.0)))
    r = Pipeline(provider_pref="deterministic", run_ica=variant != 'no_ica').analyze_signal(sig).result_json
    score = r.get("record_score") or {}
    return {"variant": variant, "id": str(key), **seen, "p": score.get("probability"), "abnormal": score.get("abnormal"), "model": score.get("model")}

if __name__ == "__main__":
    subs = [p.stem.split('_')[0] for p in sorted(D.glob('*_awake.npz'))]
    oslo = [i for i in json.loads((S / 'pick.json').read_text()) if i["set"] == "oslo"]
    jobs = [(v, s) for v in ('whole', 'first_half', 'second_half', 'no_ica') for s in subs] + [('oslo_converted', i) for i in oslo]
    with ProcessPoolExecutor(4) as pool, (S / 'variants.jsonl').open('w') as fh:
        for row in pool.map(one, jobs):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
