"""Increment 171 (the pre-registered conditions H1-H4). docs/preregistration_increment171.md
    python scripts/increment171_analyse.py WORK      WORK holds pick.json (scripts/assess_bandwidth.py pick); run after parts and variants"""
import json, sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
from neurolens.layer5_reasoning import record_signal as rs
S = Path(sys.argv[1])
M = rs.RecordSignalModel.load(ROOT / 'configs/models/record_signal_v1.npz')
rows = [json.loads(l) for l in (S/'variants.jsonl').read_text().splitlines()]
base = {(r['set'], r['id']): r for r in map(json.loads, (S/'parts.jsonl').read_text().splitlines())}
by = {(r['variant'], r['id']): r for r in rows}
four = [r['id'] for k, r in base.items() if k[0] == 'ds005620' and r['score']['abnormal']]
subs = [k[1] for k in base if k[0] == 'ds005620']
print('четверо', four, 'без оценки:', [(r['variant'], r['id']) for r in rows if r['p'] is None])
for v in ('whole', 'first_half', 'second_half', 'no_ica'):
    ab = [s for s in subs if by[(v, s)]['abnormal']]
    print(v, 'abnormal', len(ab), ab, '| из четверых ниже порога:', sum(not by[(v, s)]['abnormal'] for s in four), '| p четверых', [round(by[(v, s)]['p'], 3) for s in four])
oslo = [r for r in rows if r['variant'] == 'oslo_converted']
changed = [(r['id'], base[('ds003775', r['id'])]['score']['abnormal'], r['abnormal']) for r in oslo if r['abnormal'] != base[('ds003775', r['id'])]['score']['abnormal']]
print('Осло переведённые:', len(oslo), 'abnormal', sum(r['abnormal'] for r in oslo), 'сменили вывод', changed)
print('Осло медиана z после перевода', np.median([r['z'] for r in oslo], 0).round(2))
# H4: one band of the links replaced by the typical one of ds003775
L = np.array([r['links'] for r in oslo]); typical = np.median(L, 0); n = typical.size // len(rs.BANDS)
def p_of(r, links):
    feats = {'spectrum': np.array(r['spectrum'], np.float32), 'links': np.array(links, np.float32)}
    return M.probability(r['summary_p'], feats, r['age'])
thr = 0.1148
for b, (lo, hi) in enumerate(rs.BANDS):
    out = []
    for s in four:
        r = by[('whole', s)]; x = np.array(r['links']); x[b*n:(b+1)*n] = typical[b*n:(b+1)*n]
        out.append(round(p_of(r, x), 3))
    print(f'band {lo}-{hi}: p четверых {out} ниже порога {sum(q < thr for q in out)}')
print('все связи типичные:', [round(p_of(by[("whole", s)], typical), 3) for s in four])
d = (np.median([by[('whole', s)]['links'] for s in subs], 0) - typical)
spread = np.median(np.abs(L - typical), 0) + 1e-6
print('отличие связей ds005620 от Осло, средн. |d|/разброс по диапазонам:', [round(float(np.abs(d[b*n:(b+1)*n] / spread[b*n:(b+1)*n]).mean()), 2) for b in range(len(rs.BANDS))])
