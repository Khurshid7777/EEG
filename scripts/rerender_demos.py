"""Re-render existing demo pages with the current page template (data block kept as is):
    PYTHONPATH=src python scripts/rerender_demos.py docs/demo/*.html
Only the template changes; no recomputation, so the numbers on the pages stay identical."""
import json
import re
import sys

import yaml
from pathlib import Path

tpl = (Path(__file__).resolve().parents[1] / "src/neurolens/outputs/regional_view.html").read_text(encoding="utf-8")
head, tail = tpl.split("const V=/*__DATA__*/null;", 1)
for f in sys.argv[1:]:
    p = Path(f); old = p.read_text(encoding="utf-8")
    m = re.search(r"const V=(\{.*?\});\n", old, re.S)
    if not m:
        print("skip", f); continue
    v = json.loads(m.group(1))
    te = v.get("teaching") if isinstance(v.get("teaching"), dict) else None
    if te is not None and not te.get("mechanisms"):  # older pages: add the mechanism cards (text only, no numbers touched)
        te["mechanisms"] = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/atlas/mechanism_cards_v1.yaml").read_text(encoding="utf-8"))["cards"]
    if "sleep_panel" not in v:  # phase 4 blocks are computed from the embedded series (no recomputation of the original numbers)
        from neurolens.outputs.phase4 import shift_summary, sleep_panel
        v["sleep_panel"] = sleep_panel(v["series"], v.get("hypnogram"))
        v["shift"] = None if v.get("hypnogram") else shift_summary(v["series"], v.get("monitor"))
    data = json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    p.write_text(head + "const V=" + data + ";" + tail, encoding="utf-8"); print("ok", f)
