"""Build src/neurolens/outputs/brain_mesh.json: the fsaverage5 average cortex with Desikan-Killiany gyri as centres.

    python scripts/build_brain_asset.py SOURCES
SOURCES holds: fsaverage5/{pial,sulc}_{left,right}.gii.gz (nilearn wheel, nilearn/datasets/data/fsaverage5),
aparc_fsa5.csv and ENIGMA_LICENSE (github.com/MICA-MNI/ENIGMA), FREESURFER_LICENSE (github.com/freesurfer/freesurfer),
NILEARN_LICENSE. Page axes: the patient's left is +x, up is +y, the nose is +z."""
import base64
import gzip
import json
import sys
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neurolens.layer3_features.regional import REGIONS  # noqa: E402

N = 10242                                   # vertices per hemisphere
ZONES = {"frontal": [3, 12, 14, 18, 19, 20, 27, 28, 32], "central": [17, 22, 24], "temporal": [1, 6, 7, 9, 15, 16, 30, 33, 34],
         "parietal": [8, 25, 29, 31], "occipital": [5, 11, 13, 21]}          # aparc indices; the rest is outside the zones
CENTERS = {"movement": [24], "sensation": [22], "vision": [21], "hearing": [34], "broca": [18, 20], "wernicke": [30],
           "prefrontal": [27], "spatial": [29]}
LEFT_ONLY = ("broca", "wernicke")
WERNICKE_BEHIND_MM = -30.0                  # posterior part of the superior temporal gyrus (no agreed border)
MNE_NAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def gii(path):
    out = []
    for a in ET.fromstring(gzip.open(path).read()).iter("DataArray"):
        t = {"NIFTI_TYPE_FLOAT32": "<f4", "NIFTI_TYPE_INT32": "<i4"}[a.get("DataType")]
        dims = [int(a.get(f"Dim{i}")) for i in range(int(a.get("Dimensionality")))]
        out.append(np.frombuffer(zlib.decompress(base64.b64decode(a.find("Data").text)), t).reshape(dims))
    return out


def page(p):
    return np.stack([-p[..., 0], p[..., 2] - 12, p[..., 1] + 18], -1) / 78


def main(src: Path) -> None:
    import mne

    pts, tris, sulc = [], [], []
    for i, h in enumerate(("left", "right")):
        v, f = gii(src / f"fsaverage5/pial_{h}.gii.gz")
        pts.append(v)
        tris.append(f + i * N)
        sulc.append(gii(src / f"fsaverage5/sulc_{h}.gii.gz")[0].ravel())
    P, F, sulc = np.vstack(pts), np.vstack(tris), np.concatenate(sulc)
    lab = np.loadtxt(src / "aparc_fsa5.csv").astype(int).ravel()
    lab = np.where(lab > 35, lab - 35, lab)
    right = np.arange(len(P)) >= N
    zone = np.full(len(P), 10)
    for i, ids in enumerate(ZONES[r] for r in REGIONS):
        zone = np.where(np.isin(lab, ids), i * 2 + right, zone)
    center, labels = np.zeros(len(P), int), []
    for i, (cid, ids) in enumerate(CENTERS.items(), 1):
        for side, mine in (("L", ~right), ("R", right)):
            if side == "R" and cid in LEFT_ONLY:
                continue
            m = mine & np.isin(lab, ids)
            if cid == "wernicke":
                m &= P[:, 1] < WERNICKE_BEHIND_MM
            center[m] = i
            q = P[m]
            at = q[np.argmin(np.linalg.norm(q - q.mean(0), axis=1))]
            labels.append({"center": cid, "side": side, "at": page(at).round(3).tolist()})
    pos = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    el = [{"name": c, "at": page(pos[MNE_NAME.get(c, c)] * 1000).round(3).tolist()} for cs in REGIONS.values() for c in cs]
    b = lambda x: base64.b64encode(x.tobytes()).decode()
    s = np.clip((sulc - sulc.min()) / (sulc.max() - sulc.min()) * 255, 0, 255)
    out = ROOT / "src/neurolens/outputs"
    (out / "brain_mesh.json").write_text(json.dumps({
        "p": b(np.round(page(P) * 20000).astype("<i2")), "f": b(F.astype("<u2")), "s": b(s.astype("u1")),
        "z": b(zone.astype("u1")), "c": b(center.astype("u1")), "centers": list(CENTERS), "labels": labels, "electrodes": el}) + "\n", encoding="utf-8")
    (out / "BRAIN_LICENSES.txt").write_text(
        "brain_mesh.json holds the fsaverage5 average cortical surface and sulcal depth (FreeSurfer, as packaged by nilearn)\n"
        "and the Desikan-Killiany gyri on it (as packaged by the ENIGMA Toolbox), re-encoded. Licences of the three sources follow.\n\n"
        + "\n\n".join(f"==== {n} ====\n\n" + (src / f"{n}_LICENSE").read_text(encoding="utf-8") for n in ("FREESURFER", "ENIGMA", "NILEARN")), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
