"""Increment 91 sanity run: atlas record checks on real resting EEG (eegmat baseline, _1 files). No tuning; exact counts.

    PYTHONPATH=src python scripts/run_atlas_check.py OUT.jsonl
"""
import json
import sys
from pathlib import Path

from neurolens.layer1_ingest.registry import ingest
from neurolens.outputs.regional_view import build_view

out = Path(sys.argv[1])
rows = []
for f in sorted(Path("data/eegmat").glob("Subject*_1.edf")):
    try:
        sig = ingest(str(f))
        v = build_view(sig.signal, list(sig.channel_names), sig.sampling_rate_hz, {}, age_years=25.0)
        chk = {r["id"]: r for r in v["atlas"]["check"]["rows"]}
        rows.append({"file": f.name, **{k: chk[k]["status"] for k in chk},
                     "obs": chk["posterior_alpha_dominance"]["observed"], "asym": chk["asymmetry_corridor"]["observed"]})
    except Exception as exc:  # noqa: BLE001
        rows.append({"file": f.name, "error": str(exc)[:120]})
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
ok = [r for r in rows if "error" not in r]
from collections import Counter
for k in ("posterior_alpha_dominance", "asymmetry_corridor", "pdr_age_band", "alpha_reactivity"):
    print(k, dict(Counter(r[k] for r in ok)))
print("n=", len(ok), "errors=", len(rows) - len(ok))
