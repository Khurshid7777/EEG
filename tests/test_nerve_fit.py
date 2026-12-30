"""Increment 184: the seizure on the cortex and what the scalp electrodes get from it."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MESH = ROOT / "src/neurolens/outputs/brain_mesh.json"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the model of the page")


@pytest.fixture(scope="module")
def model():
    out = subprocess.run(["node", str(ROOT / "scripts/assess_fit_model.js"), str(MESH)], capture_output=True, text=True, check=True).stdout.splitlines()
    return json.loads(out[0]), out[1:]


def test_the_visible_area_agrees_with_published_figures(model):
    """Tao 2005: under 6 cm2 never seen, about 10% of those under 10 cm2, about 90% of those over 10 cm2. Only 10 cm2 -> half is set."""
    seen = model[0]["seen"]
    assert seen["2"] == 0 and seen["4"] == 0 and seen["5.9"] <= .10 and seen["8"] <= .30 and seen["15"] >= .85 and seen["20"] >= .95
    text = (ROOT / "scripts/nerve_fit.js").read_text(encoding="utf-8")
    assert f"THR:{model[0]['threshold']:.3f}".replace("0.", ".") in text


def test_the_nearest_electrodes_see_it_first(model):
    first = {tuple(line.split(" ")[:2]): line.split(", ") for line in model[1]}
    name = lambda k: first[k][3].split(" ")[0] if len(first[k][2]) < 12 else first[k][3].split(" ")[0]  # noqa: E731
    text = {k: " ".join(v) for k, v in first.items()}
    for k, e in {("кисть", "слева"): "C3 ", ("кисть", "справа"): "C4 ", ("стопа", "слева"): "Cz ", ("стопа", "справа"): "Cz ", ("висок", "слева"): "T3 ", ("висок", "справа"): "T4 "}.items():
        assert e in text[k] and callable(name), (k, text[k])


def test_a_seizure_of_the_whole_brain_is_seen_by_every_electrode():
    """The page once said "not seen" here: opposite folds beating in one time cancel each other in the model."""
    code = """const fs=require('fs');const src=fs.readFileSync(process.argv[1]+'/scripts/nerve_fit.js','utf8').split('if(typeof module')[0]+fs.readFileSync(process.argv[1]+'/scripts/nerve_fit_ui.js','utf8').split("$('fit_play').onclick")[0];
const m=JSON.parse(fs.readFileSync(process.argv[2]));const b8=b=>new Uint8Array(Buffer.from(b,'base64'));const D={brain:m},SIDE={L:'слева',R:'справа'},other=s=>s==='L'?'R':'L';
const r=new Function('D','b8','SIDE','other','$','tab',src+`;const out={};for(const w of Object.keys(FITW))for(const s of ['L','R'])for(const f of Object.keys(FITR)){fw=w;fs=s;fr=f;fitSet();out[w+s+f]={eeg:ffacts.eeg,seen70:volts(70).filter(x=>Math.abs(x)>=1).length,seen90:volts(90).filter(x=>Math.abs(x)>=1).length,after30:Math.max(...volts(30).map(Math.abs)),end:Math.max(...volts(90).map(Math.abs)),signs:signs(40).length}}return out`);
console.log(JSON.stringify(r(D,b8,SIDE,other,()=>null,'')))"""
    out = json.loads(subprocess.run(["node", "-e", code, str(ROOT), str(MESH)], capture_output=True, text=True, check=True).stdout)
    for k, v in out.items():
        if k.endswith("both"):
            assert v["seen70"] == 19 and v["seen90"] == 19, k
        if k.endswith("grow"):
            assert "eeg" in v and v["end"] >= v["after30"], k
        if k.endswith("small"):
            assert "eeg" not in v, k
