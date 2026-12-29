"""Draw figures/results.png from results/*.json: one-way vs two-way context for LSTM and Mamba."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
R = {k: [json.load(open(f'results/{k}_{s}.json'))['test'] for s in range(3)] for k in ('lstm', 'bilstm', 'mamba', 'bimamba')}
ROWS = [('clean', 'No edits'), ('echo', 'Echo *'), ('MP3', 'MP3 *'), ('white noise 20 dB', 'Light noise'), ('low-pass + noise 20 dB', 'Muffled + light noise'), ('white noise 10 dB', 'Heavy noise'), ('white noise 5 dB', 'Extreme noise *'), ('pink noise 10 dB', 'Pink noise *')]
v = lambda k, c: np.mean([r[c]['10']['iou'] for r in R[k]]); INK, SUB, ONE, TWO = '#191919', '#666666', '#f47230', '#257de0'
fig, ax = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True, facecolor='white')
for a, (o, t, name) in zip(ax, (('lstm', 'bilstm', 'LSTM'), ('mamba', 'bimamba', 'Mamba'))):
    for i, (c, _) in enumerate(ROWS):
        x, y = v(o, c), v(t, c); a.plot([x, y], [i, i], color='#c9c9c9', lw=2, zorder=1, solid_capstyle='round')
        a.scatter(x, i, s=80, color=ONE, edgecolor='white', lw=1.5, zorder=3, label='One-way' if i == 0 else None); a.scatter(y, i, s=80, color=TWO, edgecolor='white', lw=1.5, zorder=4, label='Two-way' if i == 0 else None)
        a.text(x - .012, i, f'{x:.2f}', ha='right', va='center', color=SUB, fontsize=10); a.text(y + .012, i, f'{y:.2f}', ha='left', va='center', color=INK, fontsize=10)
    a.set_title(name, loc='left', color=INK, fontsize=12, pad=10); a.set_xlim(.6, 1.05); a.set_xticks([.6, .7, .8, .9, 1]); a.grid(axis='x', color='#ececec', lw=1); a.set_axisbelow(True)
    a.tick_params(length=0, colors=SUB); [s.set_visible(False) for s in a.spines.values()]; a.set_xlabel('Overlap with the true watermarked sections (1 = perfect)', color=SUB, fontsize=10)
ax[0].set_yticks(range(len(ROWS)), [r[1] for r in ROWS], color=INK); ax[0].invert_yaxis()
fig.suptitle('In this test, hearing both directions helped. Switching to Mamba did not.', x=.012, y=.985, ha='left', color=INK, fontsize=15, fontweight='bold')
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper left', bbox_to_anchor=(.004, .935), ncol=2, frameon=False, labelcolor=INK, handletextpad=.2, columnspacing=1.2)
fig.text(.012, .012, '* Edit not used in training.  Mean of 3 training runs, 28 minutes of held-out speech.  Axis starts at 0.6.', color=SUB, fontsize=9.5)
fig.tight_layout(rect=(0, .035, 1, .89)); fig.savefig('figures/results.png', dpi=200)
