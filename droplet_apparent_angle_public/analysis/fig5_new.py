# -*- coding: utf-8 -*-
"""fig5_new.py — 重画 fig5：统一球冠 R0 + Bo 修正 sqrt(1+Bo/2)。"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

AN = os.path.dirname(os.path.abspath(__file__))
DAT = os.path.join(AN, 'apparent_angle')
G98 = os.path.join(AN, 'apparent_angle_g9.8')
SUP = os.path.join(AN, 'apparent_angle_supplement')
OUT = AN

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.linewidth': 0.6,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0,
    'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'legend.frameon': False, 'legend.fontsize': 7, 'lines.linewidth': 1.0,
})
CM = 1/2.54

ANGLES = [45, 60, 75, 90]
ELLS = [0.03, 0.06, 0.09, 0.12]

def c_coef(th, er):
    return 9*(er-1)/(2*(er+2)**2)*(1-np.cos(np.radians(th)))

def read_prof(d, tag, U):
    p = os.path.join(d, f'{tag}_U{int(U)}.csv')
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    e = np.array([float(x['ell_over_R0']) for x in rows])
    t = np.array([float(x['theta_app_deg']) for x in rows])
    return e, t

def summary(d, tag):
    p = os.path.join(d, f'summary_{tag}.csv')
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []

def load_case(th, g, er):
    """返回 (U, Gamma_sphere, Bo, eU_new, tU, e0_new, t0)，统一球冠 R0。"""
    Bo = 0.0 if g == 0 else 0.8155
    if g == 0 and er == 80:
        d, tag = DAT, f't{th}'
    elif g == 9.8 and er == 80:
        if th in [60, 90]:
            d, tag = G98, f't{th}'
        else:
            d, tag = SUP, f't{th}_g9_er80'
    else:
        d, tag = SUP, f't{th}_g{int(g)}_er40'

    # 球冠 R0（g=0 的 summary）
    R0_sphere = None
    d0, tag0 = (DAT, f't{th}') if er == 80 else (SUP, f't{th}_g0_er40')
    s0 = summary(d0, tag0)
    if s0:
        R0_sphere = float(s0[0]['R0'])
    # 本工况实际 R0
    s9 = summary(d, tag)
    if not s9 or R0_sphere is None:
        return []
    R0_used = float(s9[0]['R0'])
    scale = R0_used / R0_sphere   # ℓ/R0 重映射因子

    e0, t0 = read_prof(d, tag, 0)
    if e0 is None:
        return []
    e0_new = e0 * scale
    out = []
    for r in s9:
        U = float(r['U'])
        if U == 0:
            continue
        G = float(r['Gamma'])
        G_sphere = G / scale    # 球冠 R0 的 Gamma（Γ ∝ R0）
        eU, tU = read_prof(d, tag, U)
        if eU is None:
            continue
        eU_new = eU * scale
        out.append((U, G_sphere, Bo, eU_new, tU, e0_new, t0))
    return out

fig, ax = plt.subplots(figsize=(8.6*CM, 6.6*CM))

CASES = [(0.0, 80.0, '^', True, '#1f77b4'),
         (9.8, 80.0, '^', False, '#d62728'),
         (0.0, 40.0, 'o', True, '#2ca02c'),
         (9.8, 40.0, 'o', False, '#9467bd')]
for g, er, mk, hollow, cc in CASES:
    for th in ANGLES:
        for U, G, Bo, eU, tU, e0, t0 in load_case(th, g, er):
            if th == 45 and U > 2000:
                continue
            thU = np.interp(ELLS, eU, tU)
            th0 = np.interp(ELLS, e0, t0)
            x = c_coef(th, er)*np.sin(np.radians(th))*G*np.array(ELLS)
            x = x / np.sqrt(1.0 + Bo/2.0)   # 横轴 = 完整公式（含 Bo 修正）
            y = -(np.cos(np.radians(thU)) - np.cos(np.radians(th0)))
            ax.plot(x, y, mk, ms=4.5, mfc='none' if hollow else cc,
                    mec=cc, mew=0.8, alpha=0.85, ls='none')

xx = np.array([5e-4, 0.2])
ax.plot(xx, xx, ls=':', lw=0.8, color='0.4')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(5e-4, 0.2); ax.set_ylim(5e-4, 0.2)
ax.set_xlabel(r'$c(\theta_Y,\varepsilon_r)\sin\theta_Y\,\Gamma\,\ell/R_0\,/\,\sqrt{1+\mathrm{Bo}/2}$')
ax.set_ylabel(r'$-\delta\cos\theta_{\rm app}$')
ax.tick_params(labelsize=7)

case_handles = [Line2D([], [], color='#1f77b4', marker='^', ls='none', ms=5, mfc='none', mew=0.9, label=r'$\mathrm{Bo}{=}0,\ \varepsilon_r{=}80$'),
                Line2D([], [], color='#d62728', marker='^', ls='none', ms=5, mfc='#d62728', mew=0.9, label=r'$\mathrm{Bo}{=}0.82,\ \varepsilon_r{=}80$'),
                Line2D([], [], color='#2ca02c', marker='o', ls='none', ms=5, mfc='none', mew=0.9, label=r'$\mathrm{Bo}{=}0,\ \varepsilon_r{=}40$'),
                Line2D([], [], color='#9467bd', marker='o', ls='none', ms=5, mfc='#9467bd', mew=0.9, label=r'$\mathrm{Bo}{=}0.82,\ \varepsilon_r{=}40$'),
                Line2D([], [], color='0.4', ls=':', lw=1.0, label=r'$\mathrm{Eq.}\ (12)$')]
ax.legend(handles=case_handles, loc='lower right', handlelength=1.5, labelspacing=0.35)

out = os.path.join(os.path.dirname(AN), 'figures', 'fig5.png')
fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.03)
print('saved', out)
