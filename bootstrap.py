"""Paired bootstrap over the 28 test recordings: IoU differences between designs, averaged over seeds."""
import json, numpy as np
from analyze import q, C
rng = np.random.default_rng(0); B = rng.integers(len(q), size=(10000, len(q)))
def parts(k):
    out = {}
    for c in C:
        I, U = [], []
        for s in range(3): h = np.load(f'models_out/{k}_{s}_logits.npz')[c] > 0; I.append((h & q).sum(1)); U.append((h | q).sum(1))
        out[c] = np.array(I), np.array(U)
    return out
P = {k: parts(k) for k in ('lstm', 'mamba', 'tcn', 'bilstm', 'bimamba')}
def iou(p, b): return np.mean([p[0][s][b].sum(-1) / p[1][s][b].sum(-1) for s in range(3)], 0)
R = {}
for a, b in (('bilstm', 'lstm'), ('bimamba', 'mamba'), ('mamba', 'lstm'), ('bimamba', 'bilstm'), ('tcn', 'bilstm')):
    print(f'\n{a} minus {b}')
    for c in C:
        d = iou(P[a][c], B) - iou(P[b][c], B); m = float(iou(P[a][c], np.arange(len(q))) - iou(P[b][c], np.arange(len(q)))); lo, hi = np.percentile(d, [2.5, 97.5]); R[f'{a}-{b}|{c}'] = [m, float(lo), float(hi)]
        print(f'  {c:24s} {m:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]', '' if lo <= 0 <= hi else '*')
json.dump(R, open('results/bootstrap.json', 'w'), indent=1)
