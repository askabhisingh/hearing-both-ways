"""train.py KIND SEED STEPS [LR] [TAG]: train one temporal core on cached features, evaluate on held-out speakers."""
import json, os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from models import build
torch.set_num_threads(1); kind, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lr = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-3; tag = sys.argv[5] if len(sys.argv) > 5 else ''
X = [np.load(f'data/train_x{i}.npy', mmap_mode='r') for i in range(4)]; M = [np.load(f'data/train_m{i}.npy') for i in range(4)]
torch.manual_seed(seed); rng = np.random.default_rng(seed); net = build(kind)
o = torch.optim.AdamW(net.parameters(), lr, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=steps, pct_start=.1); t0 = time.time(); ls = []
for s in range(steps):
    a, b, c = rng.integers(4, size=16), rng.integers(len(X[0]), size=16), rng.integers(251, size=16)          # random 5 s crops
    x = torch.from_numpy(np.stack([X[i][j, k:k + 250] for i, j, k in zip(a, b, c)])).float(); m = torch.from_numpy(np.stack([M[i][j, k:k + 250] for i, j, k in zip(a, b, c)]))
    l = F.binary_cross_entropy_with_logits(net(x).squeeze(-1), m); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sch.step(); ls.append(l.item())
tr = time.time() - t0; net.eval(); Z = [np.load(f'data/test{i}.npz') for i in range(4)]; q = np.concatenate([z['mask'] for z in Z]) > 0
def score(p):                                                    # p, q: recordings x frames
    h = p > 0; th = np.quantile(p[~q], .99); return dict(iou=float((h & q).sum() / (h | q).sum()), fpr=float(h[~q].mean()), tpr=float(h[q].mean()), tpr_at_1fpr=float((p[q] > th).mean()))
R = dict(kind=kind, seed=seed, steps=steps, lr=lr, params=sum(p.numel() for p in net[2].parameters()), train_s=tr, loss=float(np.mean(ls[-50:])), test={})
P = {}
with torch.no_grad():
    for c in Z[0]['conds']:
        x = torch.from_numpy(np.concatenate([z['x ' + c] for z in Z])).float(); R['test'][str(c)] = {}
        for sec in (1, 5, 10, 60):                                # same frames, different amount of context per pass
            L = sec * 50; p = net(x.reshape(-1, L, 512)).reshape(len(x), -1).numpy(); R['test'][str(c)][sec] = score(p)
            if sec == 10: P[str(c)] = p.astype('float16')
out = f'results/sensitivity/{kind}_{seed}_{tag}.json' if tag else f'results/{kind}_{seed}.json'; json.dump(R, open(out, 'w'))
if not tag: np.savez(f'models_out/{kind}_{seed}_logits.npz', **P); torch.save(net.state_dict(), f'models_out/{kind}_{seed}.pt')
print(f"{kind:8s} seed {seed} {tag} core {R['params']/1e3:.1f}k train {tr:.0f}s loss {R['loss']:.3f} IoU@10s " + ' '.join(f"{v[10]['iou']:.3f}" for v in R['test'].values()), flush=True)
