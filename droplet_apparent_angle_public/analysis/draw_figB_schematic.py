# -*- coding: utf-8 -*-
"""draw_figB_schematic.py — 附录 B 的 BEM 形状求解示意图：弧长 s、切线角 ψ、r/z 坐标、apex、接触线。"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CM = 1/2.54
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 9,
})

THY = np.deg2rad(60)      # 接触角
R = 1.0                   # 归一化球冠半径
tt = np.linspace(0, THY, 200)
rr = R*np.sin(tt)
zz = R*(np.cos(tt) - np.cos(THY))   # 接触线在 z=0
h = R*(1 - np.cos(THY))
rc = R*np.sin(THY)

fig, ax = plt.subplots(figsize=(8.0*CM, 5.8*CM))
ax.plot(rr, zz, 'k-', lw=1.6)

# 对称轴（r=0）与基板（z=0）
ax.plot([0, 0], [0, h*1.35], 'k--', lw=0.7, alpha=0.5)      # 对称轴
ax.plot([-0.06, rc*1.22], [0, 0], 'k-', lw=1.0)              # 基板
# 基板下方阴影
ax.fill_between([-0.06, rc*1.22], 0, -0.06, color='0.85', zorder=0)
ax.text(rc*1.06, -0.10, 'substrate', ha='left', va='top', fontsize=8, color='0.3')

# 坐标轴
ax.annotate('', xy=(rc*1.20, 0), xytext=(-0.04, 0),
            arrowprops=dict(arrowstyle='->', lw=1.0))
ax.text(rc*1.20, -0.02, r'$r$', ha='right', va='top', fontsize=10)
ax.annotate('', xy=(0, h*1.30), xytext=(0, 0),
            arrowprops=dict(arrowstyle='->', lw=1.0))
ax.text(0.03, h*1.30, r'$z$', ha='left', va='bottom', fontsize=10)

# apex 与高度 h
ax.plot(0, h, 'o', ms=3.5, mfc='k', mec='k')
ax.text(-0.02, h*1.02, r'apex $(s=0)$', ha='right', va='bottom', fontsize=8)
ax.annotate('', xy=(0.14, 0), xytext=(0.14, h),
            arrowprops=dict(arrowstyle='<->', lw=0.9, color='0.25'))
ax.text(0.17, h/2, r'$h$', ha='left', va='center', fontsize=10)

# 接触线
ax.plot(rc, 0, 'o', ms=3.5, mfc='k', mec='k')
ax.text(rc*0.98, -0.02, r'contact line $(s=L)$', ha='right', va='top', fontsize=8)

# 弧长 s（沿轮廓）
tm = THY*0.55
pm = (R*np.sin(tm), R*(np.cos(tm)-np.cos(THY)))
ax.plot(pm[0], pm[1], 'o', ms=3, mfc='w', mec='k', mew=0.8, zorder=5)
ax.annotate('', xy=(R*np.sin(tm+0.22), R*(np.cos(tm+0.22)-np.cos(THY))),
            xytext=pm, arrowprops=dict(arrowstyle='->', lw=0.9, color='0.25',
                                       connectionstyle='arc3,rad=-0.25'))
ax.text(R*np.sin(tm+0.30), R*(np.cos(tm+0.30)-np.cos(THY))+0.06, r'$s$',
        ha='left', va='bottom', fontsize=10, color='0.25')

# 切线角 ψ（在中间点画切线）
tpsi = THY*0.55
pr = R*np.sin(tpsi); pz = R*(np.cos(tpsi)-np.cos(THY))
# 切线方向（dr/dt, dz/dt）=（R cos t, -R sin t）
dr, dz = np.cos(tpsi), -np.sin(tpsi)
tl = 0.55
ax.plot([pr-dr*tl, pr+dr*tl], [pz-dz*tl, pz+dz*tl], 'r-', lw=1.0)
# 水平虚线
ax.plot([pr-0.45, pr], [pz, pz], 'k:', lw=0.7)
# ψ 弧
ang = np.arctan2(-dz, dr)   # 切线角（相对 +r 轴）
arc = np.linspace(0, ang, 40)
ax.plot(pr+0.20*np.cos(arc), pz+0.20*np.sin(arc), 'r-', lw=0.8)
ax.text(pr+0.30, pz+0.05, r'$\psi$', color='r', fontsize=10)

# 接触角 θY（接触线处切线）
tcy = THY
cr, cz = rc, 0
drc, dzc = np.cos(tcy), -np.sin(tcy)
tl2 = 0.5
ax.plot([cr-drc*tl2, cr], [cz-dzc*tl2, cz], 'b-', lw=1.0)
ax.plot([cr-0.4, cr], [0, 0], 'k:', lw=0.7)
ang2 = np.arctan2(-dzc, drc)
arc2 = np.linspace(0, ang2, 40)
ax.plot(cr+0.18*np.cos(arc2), 0.18*np.sin(arc2), 'b-', lw=0.8)
ax.text(cr+0.24, 0.05, r'$\theta_Y$', color='b', fontsize=10)

ax.set_aspect('equal')
ax.set_xlim(-0.10, rc*1.38)
ax.set_ylim(-0.20, h*1.40)
ax.axis('off')

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures', 'fig6.png')
fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved', out)
