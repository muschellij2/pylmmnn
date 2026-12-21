"""Figure: per-dataset estimates of s2b and ICC by estimator and scenario."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
ORDER = ['linear', 'joint', 'refit', 'crossfit', 'mid_cf', 'mid_val']
TICK = ['linear\nLMM', 'SGD', 'refit', 'cross-\nfit', 'mid\n(cf)', 'mid\n(val)']
SC = [('nonlinear', 'nonlinear g, s2b = 0.25'), ('linear', 'linear g, s2b = 0.25'),
      ('null', 'nonlinear g, s2b = 0')]
TRUTH = {'nonlinear': (1.0, 0.25, 0.2), 'linear': (1.0, 0.25, 0.2), 'null': (1.0, 0.0, 0.0)}
ROWS = [('s2e', 'residual variance $\\sigma^2_e$'), ('s2b', 'between-subject $\\sigma^2_b$'), ('icc', 'ICC')]
INK, INK2, MARK, GRID = '#191919', '#666666', '#257de0', '#e5e5e5'

df = pd.read_csv(os.path.join(RES, 'points.csv'), keep_default_na=False, na_values=[''])
fig, axes = plt.subplots(3, 3, figsize=(12, 8.6), sharey='row')
rng = np.random.default_rng(0)
for j, (sc, title) in enumerate(SC):
    for i, (par, lab) in enumerate(ROWS):
        ax = axes[i, j]
        s = df[df.scenario == sc]
        for k, est in enumerate(ORDER):
            v = s.loc[s.estimator == est, par].to_numpy()
            ax.scatter(k + rng.uniform(-0.15, 0.15, v.size), v, s=14, color=MARK, alpha=0.55,
                       edgecolor='white', linewidth=0.5, zorder=3)
            ax.plot([k - 0.3, k + 0.3], [np.mean(v)] * 2, color=INK, lw=2, zorder=4)
        ax.axhline(TRUTH[sc][i], color=INK2, lw=1.2, ls='--', zorder=2)
        ax.set_xticks(range(len(ORDER)), TICK if i == len(ROWS) - 1 else [''] * len(ORDER), fontsize=8.5, color=INK2)
        ax.tick_params(axis='y', labelsize=8.5, colors=INK2)
        ax.grid(axis='y', color=GRID, lw=0.8)
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
        for sp in ['left', 'bottom']:
            ax.spines[sp].set_color(GRID)
        if i == 0:
            ax.set_title(title, fontsize=10, color=INK)
        if j == 0:
            ax.set_ylabel(lab, fontsize=9.5, color=INK)
axes[1, 0].annotate('truth', xy=(-0.45, TRUTH['nonlinear'][1] + 0.01), fontsize=8, color=INK2, va='bottom', ha='left')
fig.text(0.01, 0.005, 'Simulated: 40 datasets per scenario, 200 subjects x 10 days. '
         'Dots = one dataset; bar = mean; dashed line = true value.\n'
         'LMMNN estimates: SGD at best epoch, in-sample refit, 5-fold cross-fit, and midpoints of refit with cross-fit or validation.', fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.045, 1, 1))
out = os.path.join(RES, 'estimates.png')
fig.savefig(out, dpi=150)
print(out)
