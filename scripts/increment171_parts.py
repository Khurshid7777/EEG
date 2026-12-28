"""Increment 171 (the three parts of the score, healthy recordings of two sets). docs/preregistration_increment171.md
    python scripts/increment171_parts.py WORK      WORK holds pick.json (scripts/assess_bandwidth.py pick)"""
import json, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
D = ROOT / 'data/openneuro/ds005620_200hz'; S = Path(sys.argv[1])

def one(job):
    kind, key = job
    from assess_sedation import ages
    from assess_bandwidth import load
    from neurolens.contracts.signal import PatientInfo, UnifiedSignal
    from neurolens.layer1_ingest.file_check import STANDARD_1020
    from neurolens.layer5_reasoning import record_signal as rs
    from neurolens.pipeline import Pipeline
    seen = {}
    real = rs.RecordSignalModel.probability
    def spy(self, summary_p, feats, age):
        p = real(self, summary_p, feats, age)
        seen.update(summary_p=summary_p, z=self._scaled(summary_p, feats, age).tolist(), p=p, age=age,
                    spectrum=np.asarray(feats["spectrum"]).tolist(), final=self.a["final"].tolist())
        return p
    rs.RecordSignalModel.probability = spy
    if kind == 'ds005620':
        sub = int(key); age = ages(D).get(sub, 25.0)
        sig = UnifiedSignal(signal=np.load(D / f'{sub}_awake.npz')["x"].astype(float), sampling_rate_hz=200,
                            channel_names=list(STANDARD_1020), patient=PatientInfo(age_years=age))
    else:
        sig = load(key); key = key["id"]
    r = Pipeline(provider_pref="deterministic").analyze_signal(sig).result_json
    score = r.get("record_score") or {}
    return {"set": kind, "id": str(key), **seen, "score": score,
            "summary_reasons": [x.get("feature") for x in score.get("reasons", [])][:6],
            "quality": r["recording"]["quality"]["flags"], "bad": r["recording"]["quality"].get("bad_channels")}

if __name__ == "__main__":
    items = [i for i in json.loads((S / 'pick.json').read_text()) if i["set"] == "oslo"]
    jobs = [('ds005620', p.stem.split('_')[0]) for p in sorted(D.glob('*_awake.npz'))] + [('ds003775', i) for i in items]
    with ProcessPoolExecutor(4) as pool, (S / 'parts.jsonl').open('w') as fh:
        for row in pool.map(one, jobs):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
