# -*- coding: utf-8 -*-
"""draw_fig1.py — 全量重绘 Fig.1 示意图（保持原图结构与风格）
液滴剖面 = L1 模型真实解：theta_Y=105°, g=9.8, U=0（k=1.1127）与
U=4.25 kV（k=0.9039），两个面板接触角严格相同。
输出 fig1_schematic.png (1721x750, 2x 超采样抗锯齿)
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

S = 2                        # 超采样倍数
W, H = 1721, 750
FONT = 'C:/Windows/Fonts/timesi.ttf'
FONT_R = 'C:/Windows/Fonts/times.ttf'
if not os.path.exists(FONT):   # 非 Windows 平台回退到 matplotlib 自带衬线字体
    import matplotlib.font_manager as fm
    FONT = FONT_R = fm.findfont(fm.FontProperties(family='DejaVu Serif'))

BG = (242, 242, 242)
BLUE = (68, 114, 196)
LBLUE = (150, 175, 220)
DROP = (218, 227, 243)
DASH = (150, 170, 200)
RED = (200, 30, 30)

def sc(v):
    return int(round(v * S))

im = Image.new('RGB', (W*S, H*S), BG)
d = ImageDraw.Draw(im, 'RGBA')

def text(x, y, s, size=32, italic=True, color=(0, 0, 0), sub=None):
    f = ImageFont.truetype(FONT if italic else FONT_R, sc(size))
    d.text((sc(x), sc(y)), s, font=f, fill=color)
    if sub:
        w = d.textlength(s, font=f)
        fs = ImageFont.truetype(FONT, sc(int(size*0.62)))
        d.text((sc(x)+w+sc(2), sc(y)+sc(size*0.38)), sub, font=fs, fill=color)

def dashed_line(pts, dash=10, gap=7, color=DASH, width=2):
    """沿折线画虚线"""
    pts = [(sc(x), sc(y)) for x, y in pts]
    on, acc = True, 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        L = np.hypot(x1-x0, y1-y0)
        if L == 0:
            continue
        n = max(int(L), 1)
        xs = np.linspace(x0, x1, n+1); ys = np.linspace(y0, y1, n+1)
        for i in range(n):
            seg = np.hypot(xs[i+1]-xs[i], ys[i+1]-ys[i])
            if on:
                d.line([(xs[i], ys[i]), (xs[i+1], ys[i+1])],
                       fill=color, width=sc(width))
            acc += seg
            if on and acc >= sc(dash):
                on, acc = False, 0.0
            elif not on and acc >= sc(gap):
                on, acc = True, 0.0

def arrow(p0, p1, color=BLUE, width=2.5, head=11):
    x0, y0, x1, y1 = sc(p0[0]), sc(p0[1]), sc(p1[0]), sc(p1[1])
    d.line([(x0, y0), (x1, y1)], fill=color, width=sc(width))
    ang = np.arctan2(y1-y0, x1-x0)
    for sgn in (1, -1):
        a = ang + sgn*0.42
        d.polygon([(x1, y1),
                   (x1-sc(head)*np.cos(a+np.pi), y1-sc(head)*np.sin(a+np.pi)),
                   (x1-sc(head*0.45)*np.cos(ang+np.pi),
                    y1-sc(head*0.45)*np.sin(ang+np.pi))], fill=color)

# ---------------- 几何参数（物理真实） ----------------
TH = 75.0
PXMM = 51.6                  # 像素/mm（板间距 5mm -> 258px）
YSUB = 443.0                 # 基底表面 y
TOPB, BOTB = 185.0, 443.0    # 上板下沿、下板上沿

def spheroid(k):
    th = np.radians(TH)
    return -np.sign(np.cos(th))/np.sqrt(1+k*k*np.tan(th)**2)

def profile(k, h_mm):
    """返回像素坐标剖面 [(x,y)]（相对轴心 x=0），及 (a,b,rc,h) 像素量"""
    zeta = spheroid(k)
    h = h_mm*PXMM
    b = h/(1+zeta)
    a = k*b
    rc = a*np.sqrt(1-zeta*zeta)
    u = np.linspace(-zeta, 1.0, 220)
    r = a*np.sqrt(np.maximum(1-u*u, 0))
    z = b*(u+zeta)            # 距基底高度
    pts = [(r_i, -z_i) for r_i, z_i in zip(r, z)]        # 右半，y 向上
    pts += [(-r_i, -z_i) for r_i, z_i in zip(r[::-1][1:], z[::-1][1:])]
    return pts, a, b, rc, h, zeta

# U=0 与 U=5.0kV 的 L1 解（analysis/l1_chains/l1_t75_g9.8.csv）
K0, H0 = 1.1273, 1.572
K1, H1 = 0.8745, 1.794

AXL, AXR = 410.0, 1310.0     # 左右面板液滴轴心 x

# ---------------- 电路 ----------------
def circuit(x0, closed):
    d.line([(sc(x0), sc(167)), (sc(x0), sc(255))], fill=(0, 0, 0), width=sc(2))
    d.line([(sc(x0), sc(167)), (sc(x0+25), sc(167))], fill=(0, 0, 0), width=sc(2))
    for yy in (255, 300):
        d.ellipse([sc(x0-4), sc(yy-4), sc(x0+4), sc(yy+4)],
                  outline=(0, 0, 0), width=sc(2))
    if closed:
        d.line([(sc(x0), sc(255)), (sc(x0), sc(300))], fill=(0, 0, 0), width=sc(2))
    else:
        d.line([(sc(x0), sc(300)), (sc(x0-27), sc(262))], fill=(0, 0, 0),
               width=sc(2))
    d.line([(sc(x0), sc(300)), (sc(x0), sc(378))], fill=(0, 0, 0), width=sc(2))
    d.line([(sc(x0-22), sc(378)), (sc(x0+22), sc(378))], fill=(0, 0, 0),
           width=sc(3))
    d.line([(sc(x0-14), sc(390)), (sc(x0+14), sc(390))], fill=(0, 0, 0),
           width=sc(6))
    d.line([(sc(x0), sc(390)), (sc(x0), sc(455))], fill=(0, 0, 0), width=sc(2))
    d.line([(sc(x0), sc(455)), (sc(x0+25), sc(455))], fill=(0, 0, 0), width=sc(2))

circuit(90, False)
circuit(990, True)
text(122, 354, 'U', size=34)

# ---------------- 电极板（金属渐变胶囊） ----------------
def plate(x0, x1, y0, y1, flip=False):
    grad = np.linspace(0, 1, sc(y1-y0))
    if flip:
        grad = grad[::-1]
    for i, t in enumerate(grad):
        c = int(200 - 105*t)          # 顶亮到底暗
        d.line([(sc(x0), sc(y0)+i), (sc(x1), sc(y0)+i)], fill=(c, c, c))
    d.line([(sc(x0), sc(y0)), (sc(x1), sc(y0))], fill=(235, 235, 235),
           width=sc(2))

for x0, x1 in ((115, 705), (1015, 1605)):
    plate(x0, x1, 150, 185)
    plate(x0, x1, 443, 478, flip=True)

# ---------------- 液滴 ----------------
def draw_drop(ax, k, h_mm):
    pts, a, b, rc, h, zeta = profile(k, h_mm)
    # 完整椭球虚线（先画，液滴会盖住上半部分）
    t = np.linspace(0, 2*np.pi, 400)
    ell = [(ax + a*np.cos(tt), YSUB - b*zeta + b*np.sin(tt)*-1 + b*0)
           for tt in t]
    cy = YSUB - zeta*b       # 椭球中心 y
    ell = [(ax + a*np.cos(tt), cy + b*np.sin(tt)) for tt in t]
    dashed_line(ell, dash=9, gap=7, color=DASH, width=2)
    # 液滴着色（numpy）
    poly = [(sc(ax+x), sc(YSUB+y)) for x, y in pts]
    mask = Image.new('L', (W*S, H*S), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    m = np.array(mask) > 0
    dist = distance_transform_edt(m)
    yy, xx = np.mgrid[0:H*S, 0:W*S]
    img = np.array(im, dtype=float)
    base = np.array(DROP, dtype=float)
    # 右侧加权边缘暗化
    wside = 0.25 + 0.75*np.clip((xx - sc(ax))/max(sc(rc), 1), 0, 1)
    rim = np.exp(-(dist/sc(9))**2)*wside
    dark = np.array((120, 130, 150), dtype=float)
    # 顶部左上高光
    hl = np.exp(-(((xx - sc(ax-0.35*a))/sc(0.55*a))**2 +
                  ((yy - sc(YSUB-0.75*h))/sc(0.45*h))**2))
    # 近板底轻微阴影
    botsh = 1 - 0.02*np.clip((yy - sc(YSUB-h))/sc(h), 0, 1)
    for c in range(3):
        col = base[c]*(1-rim) + dark[c]*rim
        col = col + 10*hl
        col = col*botsh
        img[..., c] = np.where(m, col, img[..., c])
    # 外侧柔和阴影
    dist_out = distance_transform_edt(~m)
    halo = np.exp(-(dist_out/sc(7))**2)*(~m)*np.clip((xx-sc(ax))/sc(rc), 0, 1)
    for c in range(3):
        img[..., c] = img[..., c]*(1-0.2*halo) + np.array((205, 212, 228))[c]*(0.2*halo)
    return Image.fromarray(np.clip(img, 0, 255).astype('uint8')), a, b, rc, h, zeta, cy

im, a0, b0, rc0, h0, z0, cy0 = draw_drop(AXL, K0, H0)
d = ImageDraw.Draw(im, 'RGBA')
im, a1, b1, rc1, h1, z1, cy1 = draw_drop(AXR, K1, H1)
d = ImageDraw.Draw(im, 'RGBA')

# 右面板：透镜虚线在液滴内部也可见（半透明叠加）
t = np.linspace(0, 2*np.pi, 400)
ell1 = [(AXR + a1*np.cos(tt), cy1 + b1*np.sin(tt)) for tt in t]
ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
dov = ImageDraw.Draw(ov)
pts_s = [(sc(x), sc(y)) for x, y in ell1]
on, acc = True, 0.0
for (x0_, y0_), (x1_, y1_) in zip(pts_s[:-1], pts_s[1:]):
    L = np.hypot(x1_-x0_, y1_-y0_)
    if L == 0:
        continue
    n = max(int(L), 1)
    xs = np.linspace(x0_, x1_, n+1); ys = np.linspace(y0_, y1_, n+1)
    for i in range(n):
        seg = np.hypot(xs[i+1]-xs[i], ys[i+1]-ys[i])
        if on:
            dov.line([(xs[i], ys[i]), (xs[i+1], ys[i+1])],
                     fill=(150, 170, 200, 110), width=sc(2))
        acc += seg
        if on and acc >= sc(9):
            on, acc = False, 0.0
        elif not on and acc >= sc(7):
            on, acc = True, 0.0
im = Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')
d = ImageDraw.Draw(im, 'RGBA')

# ---------------- 接触角标注 ----------------
def angle_marks(P, lx):
    # 红色弧：基底向左(180°) 到界面切线(180°-θ)，扫过 θ_Y（锐角）
    r = 30
    ph = np.linspace(np.radians(180-TH), np.radians(180), 60)
    arc = [(sc(P[0]+r*np.cos(p)), sc(P[1]-r*np.sin(p))) for p in ph]
    d.line(arc, fill=RED, width=sc(3))
    text(lx, P[1]-58, '\u03b8', size=30, sub='Y')

angle_marks((AXL+rc0, YSUB), 444)
angle_marks((AXR+rc1, YSUB), 1337)

# ---------------- 尺寸标注 ----------------
# 左：a、b（椭球半轴；锐角时球心低于基底，尺寸线画在板下虚线区）
arrow((AXL, YSUB+39), (AXL, YSUB+39+b0), color=BLUE, width=2.5)  # b
text(AXL-38, YSUB+39+b0*0.45, 'b', size=34)
arrow((AXL, YSUB+87), (AXL+a0, YSUB+87), color=BLUE, width=2.5)  # a
text(AXL+a0*0.55, YSUB+96, 'a', size=34)
# 右：h、r_c
arrow((AXR, YSUB), (AXR, YSUB-h1), color=BLUE, width=2.5)       # h
text(AXR-32, YSUB-h1*0.55, 'h', size=34)
arrow((AXR, YSUB+52), (AXR+rc1, YSUB+52), color=BLUE, width=2.5)  # r_c
text(AXR+rc1*0.35, YSUB+62, 'r', size=30, sub='c')

# ---------------- E0、D ----------------
arrow((1085, 215), (1085, 300), color=(120, 150, 205), width=7, head=16)
text(1042, 238, 'E', size=32, sub='0')
arrow((1652, 440), (1652, 192), color=BLUE, width=4, head=12)
arrow((1652, 192), (1652, 440), color=BLUE, width=4, head=12)
text(1666, 298, 'D', size=34)

# ---------------- ON 箭头 ----------------
body = [(745, 310), (915, 310), (915, 295), (978, 329), (915, 363),
        (915, 348), (745, 348)]
d.polygon([(sc(x), sc(y)) for x, y in body], fill=(243, 202, 170))
dashed_line(body + [body[0]], dash=8, gap=6, color=(150, 90, 60), width=2)
text(788, 313, 'ON', size=30, italic=False, color=(255, 255, 255))

# ---------------- 图例 ----------------
lg0, lg1, ly0, ly1 = 1235, 1405, 68, 92
grad = np.linspace(0, 1, sc(ly1-ly0))
for i, tt in enumerate(grad):
    c = int(200 - 105*tt)
    d.line([(sc(lg0), sc(ly0)+i), (sc(lg1), sc(ly0)+i)], fill=(c, c, c))
text(1420, 66, 'Electrode plates', size=30, italic=False)

# ---------------- 输出 ----------------
im = im.resize((W, H), Image.LANCZOS)
_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures', 'fig1.png')
im.save(_out)
print('saved', _out, im.size)
print(f'left : h={h0/S if S else h0:.0f}px rc={rc0:.0f}px  right: h={h1:.0f}px rc={rc1:.0f}px')
