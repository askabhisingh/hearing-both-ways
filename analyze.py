"""Aggregate results/*.json (mean and range over seeds) and describe the test audio."""
import json, glob, numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob('results/*_[0-9].json'))]; Z = [np.load(f'data/test{i}.npz') for i in range(4)]
q = np.concatenate([z['mask'] for z in Z]) > 0; C = [str(c) for c in Z[0]['conds']]; K = ['none', 'conv', 'lstm', 'mamba', 'tcn', 'bilstm', 'bimamba']
S = {'marked_fraction': float(q.mean()), 'recordings': len(q), 'watermark_snr_db': float(np.mean(np.concatenate([z['snr_wm'] for z in Z])))}
g = lambda k, c, s, m: [r['test'][c][str(s)][m] for r in R if r['kind'] == k]
if __name__ == '__main__':
    print(S, '\nconds', C)
    for m in ('iou', 'tpr_at_1fpr', 'fpr'):
        print(f'\n== {m} @10 s, mean [min-max] over seeds')
        for k in K: print(f'{k:8s}', ' '.join(f"{np.mean(v):.3f} [{min(v):.3f}-{max(v):.3f}]" for v in (g(k, c, 10, m) for c in C)))
    for c in ('white noise 10 dB', 'pink noise 10 dB'):
        print(f'\n== iou by context (1, 5, 10, 60 s), {c}')
        for k in K: print(f'{k:8s}', ' '.join(f"{np.mean(g(k, c, s, 'iou')):.3f}" for s in (1, 5, 10, 60)))
    print('\ntrain s', {k: round(np.mean([r['train_s'] for r in R if r['kind'] == k])) for k in K})
    json.dump(S, open('results/test_audio.json', 'w'), indent=1)
