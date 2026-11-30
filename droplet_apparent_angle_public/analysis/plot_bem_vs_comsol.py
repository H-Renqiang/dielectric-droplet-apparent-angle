# -*- coding: utf-8 -*-
"""plot_bem_vs_comsol.py — fig8: BEM vs COMSOL 静电因子验证（单图，附录 B）。"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

AN = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(AN)
OUT = os.path.join(WS, 'figures')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.linewidth': 0.6,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0,
    'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'legend.frameon': False, 'legend.fontsize': 7, 'lines.linewidth': 1.0,
})
CM = 1/2.54

KS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
KCOL = {0.4: '#1f77b4', 0.6: '#ff7f0e', 0.8: '#2ca02c', 1.0: '#d62728',
        1.2: '#9467bd', 1.4: '#8c564b', 1.6: '#e377c2'}

# COMSOL 数据（半空间 slab=false，去重）
comsol = []
seen = set()
for r in csv.DictReader(open(os.path.join(AN, 'comsol_validation.csv'))):
    if r['slab'].strip() == 'true':
        continue
    th = float(r['theta']); k = float(r['k'])
    if (th, k) in seen:
        continue
    seen.add((th, k))
    comsol.append((th, k, float(r['fhat_comsol'])))

# BEM 数据（n_surface.csv）：theta -> {k: fhat}
surf = {}
for r in csv.DictReader(open(os.path.join(AN, 'n_surface.csv'))):
    t = float(r['theta']); kk = float(r['k'])
    surf.setdefault(t, {})[round(kk, 3)] = float(r['fhat'])

fig, ax = plt.subplots(figsize=(8.6*CM, 6.2*CM))

for kk in KS:
    ts = sorted(t for t in surf if round(kk, 1) in surf[t] and t <= 90)
    fs = [surf[t][round(kk, 1)] for t in ts]
    ax.plot([t*np.pi/180 for t in ts], fs, '-', lw=1.2, color=KCOL[kk])
for th, k, fc in comsol:
    ax.plot(th*np.pi/180, fc, 'o', ms=5.0, mfc='none', mec=KCOL.get(round(k, 1), 'k'), mew=1.0)

ax.set_xlabel(r'$\theta_Y$ (rad)')
ax.set_ylabel(r'$f(\theta_Y,k)$')
ax.set_xlim(np.pi/18, np.pi/2)
ax.set_xticks([np.pi/12, np.pi/6, np.pi/4, np.pi/3, 5*np.pi/12, np.pi/2])
ax.set_xticklabels([r'$\pi/12$', r'$\pi/6$', r'$\pi/4$', r'$\pi/3$', r'$5\pi/12$', r'$\pi/2$'])
ax.tick_params(labelsize=7)
handles = [Line2D([], [], color=KCOL[kk], lw=1.2, label=rf'$k={kk}$') for kk in KS]
handles += [Line2D([], [], color='k', marker='o', ls='none', ms=5.0,
                   mfc='none', mew=1.0, label='COMSOL')]
ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 0.86),
          handlelength=1.6, ncol=2)

fig.savefig(os.path.join(OUT, 'fig8_bem_comsol.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT, 'fig8_bem_comsol.png'), dpi=300, bbox_inches='tight')
print('saved fig8_bem_comsol.png')
