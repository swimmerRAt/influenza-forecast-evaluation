"""Candidate Figure 1B: peak-magnitude error (standardized MAE over 28 observed age group-season peaks) by forecast lead,
12 models, Korea 2022-23..2025-26. Neural models = completed-week weather predictions. Input: csv/latest_12model_peak_results.csv."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

H = Path(__file__).resolve().parents[1]
d = pd.read_csv(H / 'csv/latest_12model_peak_results.csv')
d = d[d.horizon.isin(['1', '2', '3', '4'])].copy()
d['h'] = d.horizon.astype(int)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
HL = {'PP-Former': ('#257de0', 2.2, 'o'), 'Seasonal AR': ('#f47230', 1.6, 's'), 'Historical seasonal mean': ('#00b894', 1.6, 'D')}
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.grid(axis='y', color='#e7e7e7', lw=0.6); ax.set_axisbelow(True)
for m, g in d.groupby('model'):
    g = g.sort_values('h')
    if m in HL: continue
    ax.plot(g.h, g.peak_smae, color='#b5b5b5', lw=0.9, marker='o', ms=2.5, zorder=1)
for m, (c, lw, mk) in HL.items():
    g = d[d.model == m].sort_values('h')
    ax.plot(g.h, g.peak_smae, color=c, lw=lw, marker=mk, ms=4.5, zorder=3, label=m, mec='white', mew=0.6)
pp = d[d.model == 'PP-Former'].sort_values('h')
for _, r in pp.iterrows():
    ax.annotate(f'rank {int(r.rank12)}', (r.h, r.peak_smae), xytext=(0, 7), textcoords='offset points', ha='center',
                fontsize=6.5, color='#0b0b0b')
ax.plot([], [], color='#b5b5b5', lw=0.9, marker='o', ms=2.5, label='Other 9 models')
ax.set_xticks([1, 2, 3, 4], ['1', '2', '3', '4'])
ax.set_xlabel('Weeks before the observed peak (forecast lead)')
ax.set_ylabel('Peak magnitude error (standardized MAE)')
ax.set_xlim(0.7, 4.3)
ax.legend(frameon=False, fontsize=6.5, loc='upper left')
ax.text(1.0, -0.2, 'Korea, 2022–23 to 2025–26; 28 age group–season peaks; 12 models; neural models use completed-week weather.',
        transform=ax.transAxes, ha='right', fontsize=5.8, color='#555555')
fig.tight_layout()
for ext in ['png', 'pdf']:
    fig.savefig(H / f'figures/updated_figure_1b.{ext}', dpi=600, bbox_inches='tight')
fig.savefig(H / 'figures/updated_figure_1b.tif', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'})
