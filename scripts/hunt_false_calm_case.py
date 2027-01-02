"""Read the EEG case page as it stands on the screen and look for false calm (docs/increment235_protocol.md).

    python scripts/hunt_false_calm_case.py            needs a browser (playwright for node); prints every false calm"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ALL = "Fp1 Fp2 F3 F4 F7 F8 Fz C3 C4 Cz T3 T4 T5 T6 P3 P4 Pz O1 O2".split()
LEFT = ["Fp1", "F7", "F3", "T3", "C3", "T5", "P3", "O1", "Fz"]
CALM = {"urgent": r"Срочных отметок программа не нашла", "verdict": r"явных патологических паттернов не выделено", "events": r"не отметила отдельных событий", "findings": r"Находок нет|Основных находок нет"}
# name: (what changes in the result, what must be said before any calm word)
SPOILED = {
    "мало датчиков": ({"flags": ["insufficient_eeg_channels:2<4"]}, r"мало ЭЭГ-отведений|слишком мало датчиков"),
    "невозможная амплитуда": ({"flags": ["amplitude_implausible:0.1uV"]}, r"неправдоподобная амплитуда"),
    "срезаны медленные": ({"flags": ["band_cut:delta_cut"]}, r"срезали"),
    "срезаны быстрые": ({"flags": ["band_cut:beta_cut"]}, r"срезали"),
    "ослаблены медленные": ({"flags": ["band_cut:slow_weak"]}, r"ослаблены"),
    "две минуты": ({"duration": 120.0}, r"запись длится"),
    "молчит 1": ({"silent": LEFT[:1]}, r"молчал|ловил"),
    "молчат 4": ({"silent": LEFT[:4]}, r"молчал|ловили"),
    "молчат 9": ({"silent": LEFT}, r"молчал|ловили"),
    "молчат все": ({"silent": ALL}, r"молчал|ловили|сигнала нет"),
    "сплошные помехи": ({"artefact": .8}, r"занято артефактами"),
    "подписи перепутаны": ({"swapped": True}, r"перепутаны подписи"),
    "громкое начало": ({"loud": 8.0}, r"громк|начал"),
    "щелчки": ({"flags": ["electrode_pop:F3"]}, r"щелчки"),
    "из картинки": ({"flags": ["digitized_from_image"]}, r"из изображения"),
    "седация": ({"sedatives": ["propofol"]}, r"седативные"),
}
BENIGN = {"wicket", "drowsiness_slowing", "ecg_artifact"}


def marks():
    """Every kind of mark of the dictionary, sure and unsure, with the conclusion and the alarms the program itself makes of it."""
    from neurolens.contracts.events import AcnsModifiers, DetectionResult, Event, Localization
    from neurolens.contracts.signal import ClinicalContext, PatientInfo
    from neurolens.critical.safety import scan_critical_findings, scan_review_findings
    from neurolens.layer3_features.norms import NormsEngine
    from neurolens.layer4_detect.base import LABELS
    from neurolens.layer5_reasoning.physiology import PhysiologyEngine
    from neurolens.layer5_reasoning.rules_engine import build_causal_graph
    from neurolens.layer6_interpret.deterministic_provider import impression_text
    from neurolens.pipeline.config_loader import load_configs

    cfg, who = load_configs(), PatientInfo(age_years=40)
    group = {"spike": "ied", "wicket": "variant", "burst_suppression": "suppression", "ecg_artifact": "artifact"}
    p = cfg.thresholds.ictal_candidate_critical_min_probability
    for code in [None, *[c for c in LABELS if not c.startswith("neonatal")]]:
        for conf in (.95, .3) if code else (0,):
            ev = []
            if code:
                g = group.get(code, "ictal" if code.startswith("ictal") else "background" if "slowing" in code else "periodic")
                x = {"acns": AcnsModifiers(frequency_hz=2.0, iic=True)} if g == "periodic" else {}
                ev = [Event(code=code, label_ru=LABELS[code][0], label_uz=LABELS[code][1], group=g, t_start=100.0, t_end=160.0, confidence=conf, localization=Localization(channels=["F4", "C4"]), **x)]
            d = DetectionResult(events=ev)
            nodes = [n.model_dump() for n in build_causal_graph(d, ClinicalContext(), who, cfg.rule_base, PhysiologyEngine(NormsEngine(cfg.norms))).nodes]
            yield code, conf, {"events": [e.model_dump(mode="json") for e in ev], "critical_findings": [c.model_dump(mode="json") for c in scan_critical_findings(d, candidate_min_probability=p)],
                               "review_findings": [c.model_dump(mode="json") for c in scan_review_findings(d, p)], "report": {"impression": impression_text(nodes).model_dump()}}


def result(made, ch):
    return {"recording": {"patient": {"age_years": 40}, "duration_s": ch.get("duration", 1200.0), "context": {"sedatives": ch.get("sedatives") or []}, "quality": {"flags": ch.get("flags") or []}, "channel_names": ALL},
            "electrodes": {"silent": ch.get("silent") or [], "unreliable": 0, "left_out": len(ch.get("silent") or []) in range(8, 12)}, "montage_check": {"suspect": bool(ch.get("swapped"))},
            "regional": {"artefact_window_fraction": ch.get("artefact", 0)}, "loud_start": ch.get("loud"), **made}


def cases():
    from neurolens.outputs.case_dictionary import load_bedside, load_centers, load_dictionary, load_risk, load_zones
    from neurolens.outputs.case_model import build_case
    from neurolens.outputs.cortex import build_cortex
    from neurolens.outputs.findings_map import build_map
    from neurolens.outputs.seizure_risk import build_risk
    from neurolens.pipeline.config_loader import load_configs

    th, di = load_configs().thresholds, load_dictionary()
    for code, conf, made in marks():
        for name, (ch, must) in {"чистая запись": ({}, None), **SPOILED}.items():
            r = result(made, ch)
            c = build_case(r, di, th)
            c["map"] = build_map(c, r, None, load_zones())
            c["cortex"], c["risk"], c["heart"], c["page_id"] = build_cortex(c["map"], load_centers(), load_bedside()), build_risk(c, r, load_risk()), None, "x"
            yield {"code": code, "conf": conf, "spoil": name, "must": must, "case": c}


JS = r"""const {chromium}=require('playwright'),fs=require('fs');(async()=>{const d=JSON.parse(fs.readFileSync(0)),b=await chromium.launch(),g=await b.newPage();g.on('pageerror',e=>{console.error(String(e));process.exit(3)});await g.goto('file://'+process.argv[1]);await g.waitForTimeout(300);
const out=await g.evaluate(l=>l.map(c=>{C=c;zsel=null;fsel=null;render();return document.getElementById('app').innerText}),d);console.log(JSON.stringify(out));await b.close()})()"""


def texts(cs, html=None):
    from neurolens.outputs.case_page import render_case

    page = (html or render_case(cs[0]["case"])).replace("\nconst C=", "\nlet C=", 1)
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "p.html").write_text(page, encoding="utf-8")
        for i in range(0, len(cs), 150):
            p = subprocess.run(["node", "-e", JS, str(Path(tmp) / "p.html")], input=json.dumps([c["case"] for c in cs[i:i + 150]]), capture_output=True, text=True)
            if p.returncode:
                raise SystemExit(p.stderr[-800:])
            out += json.loads(p.stdout)
    return out


def false_calm(c, text):
    """Kinds of calm words that stand before the trouble is named, or beside a real finding."""
    bad = []
    for kind, rx in CALM.items():
        m = re.search(rx, text, re.I)
        if not m:
            continue
        if c["must"] and not re.search(c["must"], text[:m.start()], re.I):
            bad.append((kind, "о помехе сказано позже" if re.search(c["must"], text, re.I) else "о помехе не сказано"))
        sure = c["code"] and c["conf"] > .5 and c["code"] not in BENIGN
        if sure and (kind in ("events", "findings") and c["code"] != "spike" or kind == "verdict" and "сомнительные находки" not in text[m.start():m.start() + 260] and c["code"] != "spike"):
            bad.append((kind, "рядом настоящая находка"))
    return bad


def hunt(html=None):
    cs = list(cases())
    return cs, [(c, b, t) for c, t in zip(cs, texts(cs, html)) for b in false_calm(c, t)]


if __name__ == "__main__":
    cs, bad = hunt()
    print("страниц", len(cs), "ложных", len(bad))
    seen = {}
    for c, (kind, why), _ in bad:
        seen.setdefault((kind, why, c["spoil"]), []).append(f"{c['code']} {c['conf']}")
    for (kind, why, sp), l in sorted(seen.items()):
        print(f"- {kind} | {why} | {sp} | {len(l)} | {'; '.join(l[:4])}")
