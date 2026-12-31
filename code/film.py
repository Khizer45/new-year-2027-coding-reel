"""film.py - "new_year_2027": a pair of neon glasses, a city that pours out of them, a countdown that gets stuck,
and the 6 that breaks its loop.  Top: the scene.  Bottom: VS Code, live/new_year_2027.py typed live.
At the run, curtains close, the scene goes fullscreen and the curtains open on the whole city celebrating.
   python film.py a b out.mp4      (frames a..b-1)      |     python film.py still t1 t2 ...
"""
import sys, os, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vscode_pane as VS

W, H, FPS = 1080, 1920, 30
SH = 1280
DUR = 51.0
NF = int(DUR * FPS)
T_FS = 43.3
OYF = 320                       # world -> screen offset in fullscreen
HY = 960                        # horizon (world)
F = VS.F                        # fonts folder, set in vscode_pane.py (NY_FONTS)
rng = np.random.default_rng(2027)


def ss(a, b, x):
    y = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0, 1)
    return y * y * (3 - 2 * y)


def eo3(k):
    return 1 - (1 - np.clip(k, 0, 1)) ** 3


def hue(h, s=1.0, v=1.0):
    h = (np.asarray(h, dtype=np.float64) % 1.0)[..., None]
    k = (np.array([5.0, 3.0, 1.0]) + h * 6) % 6
    s = np.asarray(s, dtype=np.float64)[..., None] if np.ndim(s) else s
    v = np.asarray(v, dtype=np.float64)[..., None] if np.ndim(v) else v
    return v - v * s * np.clip(np.minimum(k, 4 - k), 0, 1)


def tau(t):
    """ambient time: it freezes while 2026 is stuck (28.2 - 31.4)"""
    if t < 28.2:
        return t
    if t < 31.4:
        return 28.2 + 0.02 * (t - 28.2)
    return t - 3.2 * 0.98


# ================================================================== particle splat (from the earlier reels)
class Buf:
    def __init__(self, hh, oy):
        self.h = hh; self.oy = oy
        self.fine = np.zeros(hh * W * 3, np.float32)
        self.half = np.zeros((hh // 2) * (W // 2) * 3, np.float32)
        self.xs, self.ys, self.ws, self.big, self.gl = [], [], [], [], []

    def add(self, x, y, rgb, b=1.0, big=0.0, glow=0.06):
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64) + self.oy
        b = np.broadcast_to(np.asarray(b, np.float64), x.shape)
        rgb = np.broadcast_to(np.asarray(rgb, np.float64), x.shape + (3,))
        m = (x > 1) & (x < W - 2) & (y > 1) & (y < self.h - 2) & (b > 0.003)
        if not m.any():
            return
        self.xs.append(x[m]); self.ys.append(y[m]); self.ws.append((rgb[m] * b[m, None]).astype(np.float32))
        self.big.append(np.broadcast_to(np.asarray(big, np.float64), x.shape)[m])
        self.gl.append(np.broadcast_to(np.asarray(glow, np.float64), x.shape)[m])

    def flush(self):
        if not self.xs:
            return
        x = np.concatenate(self.xs); y = np.concatenate(self.ys); w = np.concatenate(self.ws); bg = np.concatenate(self.big); gl = np.concatenate(self.gl)
        x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
        fx = (x - x0).astype(np.float32); fy = (y - y0).astype(np.float32)
        wf = w * (1 - bg[:, None]).astype(np.float32)
        idx, wt = [], []
        for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            base = ((y0 + dy) * W + x0 + dx) * 3
            for c in range(3):
                idx.append(base + c); wt.append(wf[:, c] * ww)
        self.fine += np.bincount(np.concatenate(idx), np.concatenate(wt), minlength=self.fine.size).astype(np.float32)
        hb = ((y * 0.5).astype(np.int64) * (W // 2) + (x * 0.5).astype(np.int64)) * 3
        wb = w * (bg[:, None] * 0.5 + gl[:, None]).astype(np.float32)
        self.half += np.bincount(np.concatenate([hb, hb + 1, hb + 2]), np.concatenate([wb[:, 0], wb[:, 1], wb[:, 2]]),
                                 minlength=self.half.size).astype(np.float32)
        self.xs, self.ys, self.ws, self.big, self.gl = [], [], [], [], []


# ================================================================== glyph points
_gcache = {}


def glyph_pts(s, size, n, font="mont800.ttf", seed=0):
    """n points sampled from the pixels of text s (pixel offsets from its centre)"""
    key = (s, size, n, font, seed)
    if key in _gcache:
        return _gcache[key]
    f = VS.tf(VS.font_path(font), size)
    wd = int(f.getlength(s)) + 40
    im = Image.new("L", (wd, size * 2)); ImageDraw.Draw(im).text((wd / 2, size), s, font=f, fill=255, anchor="mm")
    a = np.asarray(im)
    ys, xs = np.nonzero(a > 110)
    r = np.random.default_rng(seed + sum(map(ord, s)) * 7)
    k = r.integers(0, len(xs), n)
    p = np.stack([xs[k] + r.uniform(-0.5, 0.5, n), ys[k] + r.uniform(-0.5, 0.5, n)], 1).astype(np.float64)
    p -= np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2])
    _gcache[key] = p
    return p


# ================================================================== background: sky, stars, snow, moon
def gradient(hh, stops):
    ys = np.linspace(0, 1, hh)
    pos = np.array([s[0] for s in stops]); cols = np.array([s[1] for s in stops])
    g = np.stack([np.interp(ys, pos, cols[:, c]) for c in range(3)], 1).astype(np.float32)
    return np.repeat(g[:, None, :], W, 1)


def sky_for(hh, oy):
    hz = (HY + oy) / hh
    return gradient(hh, [(0, (0.006, 0.010, 0.040)), (hz * 0.6, (0.012, 0.022, 0.075)), (hz - 0.01, (0.030, 0.050, 0.140)),
                         (hz + 0.005, (0.008, 0.016, 0.050)), (1, (0.004, 0.008, 0.028))])


BG = {SH: sky_for(SH, 0), H: sky_for(H, OYF)}
NS = 2400
ST_X = rng.uniform(0, W, NS); ST_Y = rng.uniform(-OYF, HY, NS)
ST_B = rng.power(2.5, NS) ** 3 * 1.3 + 0.06
ST_C = hue(0.55 + rng.random(NS) * 0.2, 0.35, 1.0)
ST_PH = rng.uniform(0, 6.28, NS); ST_F = rng.uniform(0.5, 2.2, NS)
NSN = 1100                                     # falling sparkle "snow"
SN_X = rng.uniform(0, W, NSN); SN_Y0 = rng.uniform(-OYF, H, NSN); SN_V = rng.uniform(14, 40, NSN); SN_PH = rng.uniform(0, 6.28, NSN)
NM = 7000
a_ = rng.random(NM * 3) * 2 * np.pi; d_ = np.sqrt(rng.random(NM * 3))
mp = np.stack([d_ * np.cos(a_), d_ * np.sin(a_)], 1)
MOON = mp[np.hypot(mp[:, 0] + 0.42, mp[:, 1] - 0.22) > 0.86][:NM]

# ================================================================== the glasses (local units: lens radius = 1)
LX = 1.15


def superellipse(th, a=1.0, b=0.82, n=2.6):
    c, s = np.cos(th), np.sin(th)
    return a * np.sign(c) * np.abs(c) ** (2 / n), b * np.sign(s) * np.abs(s) ** (2 / n)


gparts = []
for side in (-1, 1):
    th = rng.uniform(0, 2 * np.pi, 7200); off = 1 + rng.normal(0, 0.035, th.size)
    x, y = superellipse(th); gparts.append((x * off + side * LX, y * off, np.full(th.size, 0), th, np.full(th.size, side)))
bx = rng.uniform(-0.2, 0.2, 900)
gparts.append((bx, -0.40 - 0.10 * (1 - (bx / 0.2) ** 2) + rng.normal(0, 0.018, 900), np.full(900, 1), np.zeros(900), np.zeros(900)))
for side in (-1, 1):
    u = rng.uniform(0, 1, 700)
    gparts.append((side * (2.13 + 0.45 * u), -0.32 - 0.22 * u + rng.normal(0, 0.02, 700), np.full(700, 2), u, np.full(700, side)))
for side in (-1, 1):                          # the glass itself
    th = rng.uniform(0, 2 * np.pi, 2600); rr = np.sqrt(rng.random(2600)) * 0.93
    x, y = superellipse(th); gparts.append((x * rr + side * LX, y * rr, np.full(2600, 3), th, np.full(2600, side)))
G_X = np.concatenate([g[0] for g in gparts]); G_Y = np.concatenate([g[1] for g in gparts])
G_K = np.concatenate([g[2] for g in gparts]); G_TH = np.concatenate([g[3] for g in gparts]); G_S = np.concatenate([g[4] for g in gparts])
NG = G_X.size
G_R = rng.random((4, NG))
G_ORD = np.where(G_K == 0, (G_TH % (2 * np.pi)) / (2 * np.pi) * 0.75, np.where(G_K == 3, 0.6 + 0.4 * G_R[0], 0.8 + 0.2 * G_R[0]))
G_SW_A = rng.uniform(0, 2 * np.pi, NG); G_SW_R = rng.uniform(260, 520, NG)
GLOSS = np.where(G_K == 3, np.exp(-((G_X - G_S * LX + G_Y * 0.9 + 0.25) / 0.13) ** 2), 0)      # the shine streak on each lens
G_SHAT_V = np.stack([rng.normal(0, 1, NG), rng.normal(0, 1, NG)], 1) * rng.uniform(180, 520, NG)[:, None]


def gpose(t):
    """centre and lens radius of the glasses"""
    k = ss(8.4, 15.0, t)
    cx = 540.0; cy = 470 + (232 - 470) * k; r = 165 + (128 - 165) * k
    return cx + 6 * math.sin(t * 0.7), cy + 5 * math.sin(t * 0.9), r


# lens text: each lens shows two characters, every character has its own particles
NCH = 1300
SLOT = [(-LX - 0.42, -LX + 0.42), (LX - 0.42, LX + 0.42)]
def lens_chars(t):
    """the four slot characters at time t, with the previous ones and the morph progress"""
    if t < 18.0:
        seq = [(2.6, "2026")]
    else:
        seq = [(2.6, "2026")] + [(18.0 + k, " " + f"{10 - k:02d}"[0] + f"{10 - k:02d}"[1] + " ") for k in range(11)]
    seq += [(28.75, "2026"), (31.4, "2027")]
    cur = [s for s in seq if s[0] <= t]
    if not cur:
        return None, None, 0.0, 0.0, 0.0
    t0, now = cur[-1]; prev = cur[-2][1] if len(cur) > 1 else None
    return now, prev, t - t0, t0, (cur[-2][0] if len(cur) > 1 else 0.0)


def slot_xy(s, slot):
    """characters for 4 slots: 2026 is 2|0 in the left lens, 2|6 in the right; the countdown uses slots 1 and 2"""
    return [(-LX - 0.40, 0.0), (-LX + 0.40, 0.0), (LX - 0.40, 0.0), (LX + 0.40, 0.0)][slot]


def char_local(ch, slot, mode):
    """local (lens units) points for one character in one slot"""
    p = glyph_pts(ch, 190, NCH, seed=slot) / 165.0
    if mode == "count":                       # the countdown sits big and centred in each lens
        p = glyph_pts(ch, 240, NCH, seed=slot) / 165.0
        cx = -LX if slot == 1 else LX
        return p[:, 0] + cx, p[:, 1]
    cx, cy = slot_xy(ch, slot)
    return p[:, 0] + cx, p[:, 1] + cy


SL_R = rng.random((4, NCH))


def sort_by_y(p):
    o = np.lexsort((p[0], p[1]))
    return p[0][o], p[1][o]


# ================================================================== the city (world px), built from particles
def burj_pts():
    base, top, tip = float(HY), 420.0, 318.0
    L = [(0.10, 64), (0.24, 54), (0.38, 46), (0.52, 38), (0.64, 31), (0.75, 25), (0.85, 20), (0.93, 16), (1.01, 13)]
    Rr = [(0.16, 60), (0.31, 50), (0.45, 42), (0.58, 35), (0.70, 28), (0.80, 22), (0.89, 18), (0.96, 14), (1.01, 12)]

    def wid(steps, f):
        out = np.zeros_like(f)
        for k in range(len(steps) - 1, -1, -1):
            out = np.where(f < steps[k][0], steps[k][1], out)
        return out
    P, K = [], []
    hgt = base - top
    f = rng.uniform(0, 1, 5200); side = rng.integers(0, 2, 5200)
    x = np.where(side == 0, 540 - wid(L, f), 540 + wid(Rr, f)); P.append((x, base - f * hgt)); K.append(np.full(5200, 1))
    for steps, sg in ((L, -1), (Rr, 1)):                          # setback ledges and wing lines
        for k in range(len(steps) - 1):
            fk, w0, w1 = steps[k][0], steps[k][1], steps[k + 1][1]
            n = 140; xx = 540 + sg * rng.uniform(w1, w0, n)
            P.append((xx, np.full(n, base - fk * hgt) + rng.normal(0, 0.6, n))); K.append(np.full(n, 1))
    n = 1200; ff = rng.uniform(0, 1, n)
    P.append((np.full(n, 540.0) + rng.normal(0, 0.5, n), base - ff * hgt)); K.append(np.full(n, 4))
    for frac in (-0.55, 0.55):                                    # the facade fins follow the setbacks
        n = 1400; ff = rng.uniform(0, 1, n)
        ww = np.where(frac < 0, wid(L, ff), wid(Rr, ff))
        P.append((540 + frac * ww + rng.normal(0, 0.4, n), base - ff * hgt)); K.append(np.full(n, 4))
    n = 9500; f = rng.uniform(0, 1, n); f = np.round(f * hgt / 6) * 6 / hgt
    u = rng.uniform(-1, 1, n)
    x = 540 + np.where(u < 0, u * wid(L, f), u * wid(Rr, f)) * 0.94
    P.append((x, base - f * hgt)); K.append(np.full(n, 0))
    n = 1600; s = rng.uniform(0, 1, n) ** 0.8
    P.append((540 + rng.uniform(-1, 1, n) * (4.5 * (1 - s) + 0.6), top - s * (top - tip))); K.append(np.full(n, 2))
    return np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P]), np.concatenate(K)


def skyline_pts():
    P, K, Lr = [], [], []
    r = np.random.default_rng(77)
    for layer, (n_b, hmin, hmax, dim) in enumerate([(16, 160, 420, 0.45), (20, 70, 300, 1.0)]):
        xs = np.sort(r.uniform(-20, 1100, n_b))
        for x0 in xs:
            if 455 < x0 < 625:
                continue
            w = r.uniform(34, 78) * (0.8 if layer == 0 else 1.0)
            h = r.uniform(hmin, hmax) * (1 - 0.35 * math.exp(-((x0 - 540) / 140) ** 2) * (layer == 1))
            if layer == 1 and abs(x0 - 540) < 200:
                h *= 0.7
            top = HY - h; style = r.integers(0, 4)
            n = int(w * h / 26); u = r.uniform(0, 1, n); v = r.uniform(0, 1, n)
            fy = top + np.round(v * h / 7) * 7; fx = x0 + 4 + np.round(u * (w - 8) / 6) * 6
            keep = r.random(n) < 0.72
            P.append((fx[keep], fy[keep])); K.append(np.zeros(keep.sum())); Lr.append(np.full(keep.sum(), dim))
            n = int((2 * h + w) / 1.6); s = r.uniform(0, 2 * h + w, n)
            ex = np.where(s < h, x0, np.where(s < h + w, x0 + (s - h), x0 + w))
            ey = np.where(s < h, HY - s, np.where(s < h + w, top, top + (s - h - w)))
            if style == 1:                     # slanted roof
                ey = np.where((s >= h) & (s < h + w), top - (s - h) * 0.35, ey)
            P.append((ex, ey)); K.append(np.ones(n)); Lr.append(np.full(n, dim))
            if style == 2:                     # small spire
                n = 120; q = r.uniform(0, 1, n)
                P.append((np.full(n, x0 + w / 2) + r.normal(0, 0.6, n), top - q * h * 0.25)); K.append(np.full(n, 2)); Lr.append(np.full(n, dim))
            if style == 3:                     # rounded crown
                n = 200; q = r.uniform(0, np.pi, n)
                P.append((x0 + w / 2 + np.cos(q) * w / 2, top - np.sin(q) * w * 0.35)); K.append(np.ones(n)); Lr.append(np.full(n, dim))
    n = 2200; x = r.uniform(0, W, n)                                   # promenade lights on the waterfront
    P.append((x, np.full(n, HY - 2.0) + r.normal(0, 0.8, n))); K.append(np.full(n, 3)); Lr.append(np.ones(n))
    return np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P]), np.concatenate(K), np.concatenate(Lr)


bx_, by_, bk_ = burj_pts()
sx_, sy_, sk_, sl_ = skyline_pts()
C_X = np.concatenate([bx_, sx_]); C_Y = np.concatenate([by_, sy_]); C_K = np.concatenate([bk_, sk_])
C_DIM = np.concatenate([np.ones(bx_.size), sl_]); C_BURJ = np.concatenate([np.ones(bx_.size), np.zeros(sx_.size)]).astype(bool)
NC = C_X.size
C_R = rng.random((6, NC))
C_HF = np.clip((HY - C_Y) / 640, 0, 1)
C_TE = 5.6 + 2.4 * C_R[0]                                # leaves the lens
C_SIDE = np.where(C_R[1] < 0.5, -1, 1)
C_SRC = np.stack([C_SIDE * LX + rng.normal(0, 0.35, NC), rng.normal(0, 0.3, NC)], 1)
C_TH0 = rng.uniform(0, 2 * np.pi, NC)
C_TR = 10.0 + 2.4 * C_HF + 0.6 * C_R[2]                  # rises from the ring (bottom first)
C_NZ = rng.normal(0, 1, (NC, 2))
C_LIT = 15.8 + 2.2 * C_HF + 0.25 * C_R[3]                # lights up gold (bottom first)
C_WCOL = np.where((C_R[4][:, None] < 0.82) | C_BURJ[:, None], hue(0.09 + 0.05 * C_R[5], 0.72, 1.0), hue(0.55 + 0.1 * C_R[5], 0.4, 1.0))


def ring_xy(th):
    return 540 + 400 * np.cos(th), HY - 6 + 44 * np.sin(th)


# ================================================================== fireworks
SHELL_COLS = [0.0, 0.08, 0.13, 0.33, 0.5, 0.58, 0.75, 0.83, 0.92]


class Shell:
    def __init__(self, tl, x0, bx, by, kind, h, n, r, speed=1.0, h2=None):
        self.tl, self.x0, self.bx, self.by, self.kind = tl, x0, bx, by, kind
        self.rise = 0.75 + 0.35 * r.random()
        self.tb = tl + self.rise
        self.h, self.h2 = h, (h + 0.12 if h2 is None else h2)
        if kind == "ring":
            a = r.uniform(0, 2 * np.pi, n); tilt = r.uniform(0.25, 0.9); rot = r.uniform(0, np.pi)
            vx, vy = np.cos(a), np.sin(a) * tilt
            v = np.stack([vx * np.cos(rot) - vy * np.sin(rot), vx * np.sin(rot) + vy * np.cos(rot)], 1); vz = np.zeros(n)
        else:
            z = r.uniform(-1, 1, n); a = r.uniform(0, 2 * np.pi, n); q = np.sqrt(1 - z * z)
            v = np.stack([q * np.cos(a), q * np.sin(a)], 1); vz = z
        sp = {"peony": 300, "chrys": 330, "willow": 250, "ring": 300, "crackle": 290, "palm": 360}[kind] * speed
        self.v = v * sp * r.uniform(0.85, 1.05, (n, 1))
        self.depth = 0.65 + 0.35 * (vz + 1) / 2
        self.life = {"peony": 1.9, "chrys": 2.4, "willow": 3.8, "ring": 1.8, "crackle": 2.6, "palm": 2.8}[kind] * r.uniform(0.85, 1.15, n)
        self.k = {"willow": 2.4, "palm": 1.6}.get(kind, 1.9)
        self.g = {"willow": 95, "palm": 120}.get(kind, 150)
        self.trail = {"chrys": 6, "willow": 9, "palm": 7}.get(kind, 3)
        self.fl = r.uniform(0, 6.28, n)
        self.end = self.tb + self.life.max() + 0.3

    def pos(self, a):
        e = (1 - np.exp(-self.k * a)) / self.k
        return (self.bx + self.v[:, 0] * e, self.by + self.v[:, 1] * e + self.g * (a - e) / self.k)

    def draw(self, buf, t):
        if t < self.tl or t > self.end:
            return 0
        if t < self.tb:                                   # the rocket climbs
            k = (t - self.tl) / self.rise; e = 1 - (1 - k) ** 2
            x = self.x0 + (self.bx - self.x0) * e; y = HY + (self.by - HY) * e
            ts = np.linspace(0, 1, 26) ** 1.5 * 0.25
            kk = np.clip((t - ts - self.tl) / self.rise, 0, 1); ee = 1 - (1 - kk) ** 2
            buf.add(self.x0 + (self.bx - self.x0) * ee + rng.normal(0, 1.2, 26), HY + (self.by - HY) * ee + rng.normal(0, 1.2, 26),
                    (1.0, 0.75, 0.45), (1 - ts / 0.25) * 0.9, big=0.2, glow=0.2)
            buf.add(np.array([x]), np.array([y]), (1.0, 0.95, 0.85), 3.0, big=0.5, glow=0.6)
            return 1
        a = t - self.tb
        n = len(self.life)
        cA = hue(self.h, 0.9, 1.0); cB = hue(self.h2, 0.75, 1.0)
        mix = ss(0.4, 1.4, a)
        if self.kind == "willow":
            col = np.broadcast_to(hue(0.1, 0.7, 1.0), (n, 3))
        else:
            col = cA * (1 - mix) + cB * mix
            col = np.broadcast_to(col, (n, 3))
        fade = np.clip(1 - a / self.life, 0, 1) ** 1.4
        if self.kind == "crackle":
            fade = fade * np.where(a > 0.7, (np.sin(self.fl + a * 42) > 0.2) * 1.8, 1.0)
            col = np.where(a > 0.7, np.array([1.0, 0.95, 0.8]), col)
        b = fade * self.depth * 1.15
        for j in range(self.trail):
            aj = a - j * 0.035
            if aj < 0:
                break
            x, y = self.pos(aj)
            buf.add(x, y, col, b * (1 - j / self.trail) ** 1.3 * (1.4 if j == 0 else 0.8), big=0.0, glow=0.09)
        if a < 0.35:                                      # flash
            buf.add(np.array([self.bx]), np.array([self.by]), hue(self.h, 0.4, 1.0), 60 * (1 - a / 0.35) ** 2, big=1.0, glow=1.0)
        return n


def make_shells():
    r = np.random.default_rng(31)
    S = []
    kinds = ["peony", "chrys", "willow", "ring", "crackle", "palm"]

    def add(t, xmin, xmax, ymin, ymax, kind=None, n=None):
        bx = r.uniform(xmin, xmax); x0 = bx + r.uniform(-60, 60)
        kd = kind or kinds[r.integers(0, len(kinds))]
        h = SHELL_COLS[r.integers(0, len(SHELL_COLS))]
        S.append(Shell(t, x0, bx, r.uniform(ymin, ymax), kd, h, n or int(r.uniform(320, 520)), r))
    # the first wave, right after the lenses break
    for k in range(7):
        add(31.95 + k * 0.11, 120, 960, 140, 520, n=500)
    for t in np.arange(33.6, 34.4, 0.25):
        add(t, 80, 1000, 120, 560)
    for t in np.arange(36.2, 43.0, 0.33):
        add(t, 60, 1020, 80, 640, kind=["peony", "chrys", "ring", "crackle"][r.integers(0, 4)])
    # finale (fullscreen): the whole sky
    for t in np.arange(42.9, 50.6, 0.11):
        add(t, 40, 1040, -300, 620, n=int(r.uniform(380, 600)))
    for t in np.arange(44.0, 50.6, 0.9):
        add(t, 100, 980, -250, 200, kind="willow", n=600)
    return S


SHELLS = make_shells()

# fireworks that write 2027: four shells burst, then their sparks gather into the digits
FW_X = [255, 445, 635, 825]; FW_Y = 228; FW_T = 34.6
FW_N = 2300
FW_P = [glyph_pts(c, 300, FW_N, seed=40 + i) * 0.78 for i, c in enumerate("2027")]
FW_V = [np.stack([np.cos(a), np.sin(a)], 1) * rng.uniform(60, 210, (FW_N, 1)) for a in [rng.uniform(0, 2 * np.pi, FW_N) for _ in range(4)]]
FW_R = rng.random((4, FW_N)); FW_NZ = rng.normal(0, 1, (4, FW_N, 2))
FW_H = [0.92, 0.12, 0.42, 0.6]

# ================================================================== jets writing 2027 in coloured smoke
def stroke(ch):
    """pen path for a digit, in a box x 0..1, y 0..1 (y down)"""
    if ch == "2":
        a = np.linspace(np.pi * 1.05, np.pi * 2.18, 40)
        arc = np.stack([0.5 + 0.42 * np.cos(a), 0.30 + 0.30 * np.sin(a)], 1)
        diag = np.linspace(arc[-1], [0.06, 1.0], 30)
        base = np.linspace([0.06, 1.0], [0.96, 1.0], 25)
        return np.concatenate([arc, diag, base])
    if ch == "0":
        a = np.linspace(-np.pi / 2, 1.5 * np.pi + 0.15, 90)
        return np.stack([0.5 + 0.44 * np.cos(a), 0.5 + 0.5 * np.sin(a)], 1)
    top = np.linspace([0.04, 0.0], [0.96, 0.0], 30)
    diag = np.linspace([0.96, 0.0], [0.36, 1.0], 45)
    return np.concatenate([top, diag])


def resample(p, n):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1)


JET_BOX = [(185, 105), (375, 105), (565, 105), (755, 105)]; JW, JH = 150, 250
JET_COL = [hue(0.92, 0.75, 1.0), hue(0.12, 0.8, 1.0), hue(0.38, 0.75, 1.0), hue(0.6, 0.75, 1.0)]
JT0, JT1 = 38.6, 41.4
NP_S = 1400
JETS = []
for i, ch in enumerate("2027"):
    st = resample(stroke(ch), NP_S) * np.array([JW, JH]) + np.array(JET_BOX[i])
    d0 = st[1] - st[0]; d0 /= np.linalg.norm(d0); d1 = st[-1] - st[-2]; d1 /= np.linalg.norm(d1)
    entry = np.linspace(st[0] - d0 * 700, st[0], 60); exit_ = np.linspace(st[-1], st[-1] + d1 * 900, 60)
    JETS.append(dict(stroke=st, entry=entry, exit=exit_, col=JET_COL[i], nz=rng.normal(0, 1, (NP_S, 6, 2)), r=rng.random(NP_S)))


def jet_at(j, t):
    """position and heading of jet j at time t"""
    if t < JT0 - 0.6 or t > JT1 + 0.8:
        return None
    if t < JT0:
        k = (t - JT0 + 0.6) / 0.6; p = j["entry"]
    elif t < JT1:
        k = (t - JT0) / (JT1 - JT0); p = j["stroke"]
    else:
        k = (t - JT1) / 0.8; p = j["exit"]
    i = min(len(p) - 2, int(k * (len(p) - 1)))
    f = k * (len(p) - 1) - i
    pos = p[i] * (1 - f) + p[i + 1] * f
    d = p[i + 1] - p[i]
    return pos, math.atan2(d[1], d[0])


JET_SHAPE = np.array([(22, 0), (6, -3), (-4, -14), (-9, -14), (-4, -3), (-14, -2), (-18, -7), (-21, -7), (-18, 0),
                      (-21, 7), (-18, 7), (-14, 2), (-4, 3), (-9, 14), (-4, 14), (6, 3)], np.float64)

# ================================================================== anar fountains on the waterfront
AN_X = [70, 185, 300, 405, 675, 780, 895, 1010]
AN_N = 1100
AN_R = rng.random((len(AN_X), 4, AN_N))


def anar(buf, t, t0, scale):
    for i, x0 in enumerate(AN_X):
        st = t0 + 0.12 * i
        if t < st:
            continue
        R = AN_R[i]
        life = 0.9 + 0.7 * R[0]
        age = (t - st + R[1] * life) % life
        born = (t - st) > age
        ang = (R[2] - 0.5) * 0.55
        sp = (330 + 260 * R[3]) * scale * min(1.0, (t - st) / 0.6 + 0.3)
        x = x0 + np.sin(ang) * sp * age; y = HY - 3 - np.cos(ang) * sp * age + 300 * age * age
        b = (1 - age / life) ** 1.2 * born * 0.8
        col = hue(0.1 + 0.08 * np.sin(i + t * 2) + 0.45 * (R[0] > 0.86), 0.55 - 0.4 * (age < 0.15), 1.0)
        buf.add(x, y, col, b, big=0.1, glow=0.12)
        buf.add(np.array([x0]), np.array([HY - 4.0]), (1, 0.9, 0.7), 4.0, big=0.7, glow=0.6)


# ================================================================== curtains
CT_W = 640


def curtain_tex():
    y, x = np.mgrid[0:H, 0:CT_W].astype(np.float32)
    r = np.random.default_rng(9)
    ph = np.zeros_like(x)
    for per, amp, sp in ((92, 1.0, 0.0), (37, 0.35, 1.3), (151, 0.6, 2.1)):
        ph += amp * np.cos(2 * np.pi * x / per + 0.7 * np.sin(y / 230 + sp) + sp)
    f = np.clip(0.5 + 0.32 * ph, 0, 1) ** 1.3
    sheen = np.exp(-((ph - 1.3) / 0.35) ** 2) * 0.45
    base = np.array([0.50, 0.03, 0.13], np.float32)
    tex = base * (0.12 + 0.88 * f)[..., None] + sheen[..., None] * np.array([1.0, 0.42, 0.55], np.float32)
    tex += (r.random((H, CT_W)) * 0.015)[..., None]
    tex *= (0.65 + 0.35 * (1 - y / H))[..., None]
    return np.clip(tex, 0, 1).astype(np.float32)


CTEX = curtain_tex()


def draw_curtains(img, t, hh):
    if t < 42.55 or t > 46.2:
        return
    close = float(ss(42.55, 43.2, t)); opn = float(ss(43.7, 45.9, t))
    w = int((W / 2 + 26) * close * (1 - opn))
    if w < 2:
        return
    sway = 10 * math.sin(t * 3.0)
    for side in (0, 1):
        cols = (np.arange(w) * min(2.0, max(1.0, (W / 2 + 26) / max(w, 1) * 0.9))).astype(int) % CT_W
        tex = CTEX[:hh][:, cols]
        if side == 0:
            img[:, :w] = tex
            edge = w
        else:
            img[:, W - w:] = tex[:, ::-1]
            edge = W - w
        xs = np.arange(W)[None, :]
        trim = np.exp(-((xs - edge) / 6.0) ** 2) * 1.0 + np.exp(-((xs - edge) / 26.0) ** 2) * 0.35
        img[:] = 1 - (1 - img) * (1 - np.clip(trim[..., None] * np.array([1.0, 0.78, 0.35]), 0, 1))
    vh = int(120 * (1 - opn))                       # the valance
    if vh > 2:
        img[:vh] = np.clip(np.concatenate([CTEX[:vh, :540], CTEX[:vh, :540]], 1) * 1.1, 0, 1)
        img[max(0, vh - 6):vh] = np.array([1.0, 0.8, 0.4])


# ================================================================== captions
def cap_img(text, font, size):
    f = VS.tf(VS.font_path(font), size)
    wd = int(f.getlength(text)) + 60
    im = Image.new("L", (wd, size * 2)); d = ImageDraw.Draw(im)
    d.text((30, size), text, font=f, fill=255, anchor="lm")
    a = np.asarray(im).astype(np.float32) / 255
    xs = [30 + f.getlength(text[:k]) for k in range(len(text) + 1)]
    return a, xs


def put_cap(img, ci, cx, cy, k, col, glow=1.0, op=1.0, jitter=0.0):
    a, xs = ci
    n = len(xs) - 1
    upto = xs[int(np.clip(k, 0, 1) * n)]
    m = a.copy(); m[:, int(upto) + 2:] = 0
    hh, ww = m.shape
    x0 = int(cx - ww / 2 + jitter); y0 = int(cy - hh / 2)
    if x0 < 0:
        m = m[:, -x0:]; x0 = 0
    m = m[:, :W - x0]
    g = cv2.GaussianBlur(m, (0, 0), 7) * 0.9 * glow
    reg = img[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
    reg[:] = 1 - (1 - reg) * (1 - op * np.clip(m[..., None] * np.array(col) + g[..., None] * np.array(col) * 0.6, 0, 1))


CAPS = [(0.4, 5.4, "2026 ends inside these glasses", (1.0, 0.85, 0.95)),
        (5.8, 9.6, "Open the lenses... and a city pours out", (0.75, 0.88, 1.0)),
        (18.0, 21.0, "10 seconds to 2027", (1.0, 0.88, 0.6)),
        (28.25, 30.15, "Zero... but it's still 2026?", (1.0, 0.55, 0.5)),
        (30.15, 31.55, "2026 was stuck in a loop", (1.0, 0.55, 0.5)),
        (31.55, 33.6, "So the 6 broke its loop", (0.7, 1.0, 0.75))]
CAPI = [cap_img(c[2], "mont600.ttf", 42 if len(c[2]) < 32 else 36) for c in CAPS]
END2 = cap_img("while True: celebrate()", "jbm.ttf", 34)
HNY_N = 5200
HNY_P = glyph_pts("HAPPY NEW YEAR", 150, HNY_N, font="mont800.ttf", seed=5) * 0.62
HNY_S = np.stack([rng.uniform(0, W, HNY_N), rng.uniform(-300, 900, HNY_N)], 1)
HNY_R = rng.random(HNY_N); HNY_NZ = rng.normal(0, 1, (HNY_N, 2))

# ================================================================== camera
CK = np.array([(0, 1.17, 540, 480), (5.5, 1.07, 540, 530), (8.2, 1.0, 540, 640), (12.0, 1.05, 540, 680), (16.0, 1.08, 540, 610),
               (18.0, 1.0, 540, 600), (27.8, 1.10, 540, 470), (29.4, 1.25, 560, 330), (31.0, 1.32, 610, 285), (32.4, 1.28, 600, 290),
               (33.2, 1.0, 540, 600), (35.0, 1.0, 540, 520), (38.4, 1.0, 530, 490), (41.5, 1.03, 560, 500), (43.2, 1.0, 540, 600),
               (43.3, 1.08, 540, 640), (46.0, 1.0, 540, 640), (51.0, 1.07, 540, 600)])
CAMF = [PchipInterpolator(CK[:, 0], CK[:, j]) for j in (1, 2, 3)]


def camera(t):
    z, lx, ly = [float(f(t)) for f in CAMF]
    rot = 0.5 * math.sin(t * 0.33) + 0.3 * math.sin(t * 0.19 + 1)
    shake = 0
    for tb in (32.75, 34.6 + 0.85):
        if tb < t < tb + 0.6:
            shake = 5 * (1 - (t - tb) / 0.6)
    hh, oy = (H, OYF) if t >= T_FS else (SH, 0)
    m = 1.012                                        # never show past the edge of the drawn world
    lx = float(np.clip(lx, W / 2 / z * m, W - W / 2 / z * m))
    ly = float(np.clip(ly + oy, hh / 2 / z * m, hh - hh / 2 / z * m)) - oy
    return z, rot, lx + shake * math.sin(t * 61), ly + shake * math.cos(t * 53)


# ================================================================== the frame
def scene(t):
    fs = t >= T_FS
    hh = H if fs else SH
    oy = OYF if fs else 0
    buf = Buf(hh, oy)
    stats = {}
    ta = tau(t)

    # ---- stars, moon, falling sparkle
    lvl = 0.35 + 0.45 * ss(0, 3, t)
    tw = 0.6 + 0.4 * np.sin(ta * ST_F + ST_PH)
    buf.add(ST_X, ST_Y, ST_C, ST_B * tw * lvl, big=np.clip(ST_B - 0.9, 0, 1) * 0.5)
    sy = (SN_Y0 + SN_V * ta) % (H + OYF) - OYF
    buf.add(SN_X + 14 * np.sin(ta * 0.6 + SN_PH), sy, (0.8, 0.88, 1.0), 0.35 * (0.6 + 0.4 * np.sin(ta * 3 + SN_PH * 5)) * lvl, glow=0.12)
    buf.add(150 + MOON[:, 0] * 30, 210 + MOON[:, 1] * 30, (0.85, 0.9, 1.0), 0.05 * ss(0.5, 3, t), glow=0.1)

    # ---- the glasses
    gcx, gcy, gr = gpose(t)
    shat = t >= 32.7
    if t < 34.8:
        k = ss(0.2 + 2.4 * G_ORD, 2.0 + 2.4 * G_ORD, t)                     # swirl -> glasses
        ang = G_SW_A + 1.6 * t
        swx = 540 + G_SW_R * np.cos(ang); swy = 520 + 0.33 * G_SW_R * np.sin(ang)
        lx = gcx + G_X * gr; ly = gcy + G_Y * gr
        jit = 38 * (1 - k) ** 2
        # the glass parts (lenses open) while the city pours out, then closes again
        op = float(ss(5.5, 6.2, t) * (1 - ss(8.2, 9.6, t)))
        if op > 0:
            rx = G_X - G_S * LX; ry = G_Y
            push = np.where(G_K == 3, 1 + op * (1.0 / np.maximum(np.hypot(rx / 1.0, ry / 0.82), 0.05) - 1) * 0.92, 1)
            lx = gcx + (G_S * LX + rx * push) * gr; ly = gcy + ry * push * gr
        x = swx + (lx - swx) * eo3(k) + G_R[1] * jit - jit / 2
        y = swy + (ly - swy) * eo3(k) + G_R[2] * jit - jit / 2
        hrim = 0.80 + 0.12 * np.sin(G_TH + t * 0.9) + 0.06 * G_S
        col = np.where(G_K[:, None] == 3, np.array([0.55, 0.75, 1.0]), hue(hrim, 0.85, 1.0))
        spec = np.where(G_K == 0, np.exp(-((G_TH % (2 * np.pi) - 3.9) / 0.35) ** 2) * 1.8, 0)
        col = col * (1 - np.clip(spec, 0, 1)[:, None]) + np.clip(spec, 0, 1)[:, None]
        b = np.where(G_K == 3, 0.06 + 0.55 * GLOSS, np.where(G_K == 2, 0.45, 0.9)) * (0.25 + 0.75 * k) * (1 + spec)
        b = b * (1 + 0.5 * np.exp(-((t - 18.0 - np.floor(max(t - 18, 0))) / 0.12) ** 2) * (18 <= t < 28.5))
        if shat:
            a = t - 32.7
            x = x + G_SHAT_V[:, 0] * a; y = y + G_SHAT_V[:, 1] * a + 140 * a * a
            b = b * np.clip(1 - a / 1.9, 0, 1) * (1 + 2.5 * math.exp(-a * 6))
        buf.add(x, y, col, b, big=0.25 * (1 - k), glow=0.07)
        stats["glasses"] = f"{int(np.mean(k) * 100)}%"

        # ---- the year inside the lenses
        now, prev, dt, t0, tp = lens_chars(t)
        if now is not None:
            glitch = (28.75 <= t < 31.4) and (math.sin(t * 37) > 0.35 or (t - 28.75) < 0.25)
            for slot in range(4):
                cn, cp = now[slot], (prev[slot] if prev else " ")
                if cn == " " and cp == " ":
                    continue
                mode_n = "count" if (18.0 <= t0 < 28.75) else "year"
                mode_p = "count" if (18.0 <= tp < 28.75) else "year"
                mdur = 1.0 if (t0 == 31.4 and slot == 3) else 0.32
                m = float(eo3(min(1.0, dt / mdur)))
                pn = char_local(cn, slot, mode_n) if cn != " " else None
                pp = char_local(cp, slot, mode_p) if cp != " " else None
                if t0 == 31.4 and slot == 3 and pn is not None:
                    pn = sort_by_y(pn); pp = sort_by_y(char_local("6", 3, "year"))
                if pn is None:
                    px, py = pp; bb = 1 - m
                elif pp is None or cp == cn and mode_n == mode_p:
                    px, py = pn; bb = 1.0 if pp is not None else m
                    if pp is None:
                        px = px * (0.6 + 0.4 * m); py = py * (0.6 + 0.4 * m)
                else:
                    sc = math.sin(math.pi * m) * (0.35 if mdur < 0.5 else 0.12)
                    px = pp[0] + (pn[0] - pp[0]) * m + (SL_R[0] - 0.5) * sc
                    py = pp[1] + (pn[1] - pp[1]) * m + (SL_R[1] - 0.5) * sc
                    bb = 1.0
                if t < 2.6 + 1.8:
                    bb = bb * ss(2.6 + 1.0 * SL_R[2], 3.4 + 1.0 * SL_R[2], t)
                if 5.4 < t < 9.6:
                    bb = bb * (1 - 0.75 * float(ss(5.4, 5.9, t) * (1 - ss(8.6, 9.6, t))))
                X = gcx + px * gr; Y = gcy + py * gr
                c = hue(0.11, 0.55, 1.0)
                if 18.0 <= t < 28.75:
                    c = hue(0.11 - 0.11 * ss(25.0, 28.0, t), 0.6, 1.0)
                if 28.75 <= t < 31.4:
                    c = np.array([1.0, 0.25, 0.22])
                    if glitch:
                        X = X + np.where(np.sin(Y * 0.11 + t * 90) > 0.6, 14, 0)
                        buf.add(X - 5, Y, (1.0, 0.0, 0.2), bb * 0.6, glow=0.05); buf.add(X + 5, Y, (0.0, 0.6, 1.0), bb * 0.6, glow=0.05)
                if t >= 31.4:
                    c = hue(0.11, 0.35 * (slot != 3) + 0.0, 1.0) if slot != 3 else np.array([0.75, 1.0, 0.8])
                if shat:
                    a = t - 32.7
                    X = X + (SL_R[0] - 0.5) * 900 * a; Y = Y + (SL_R[1] - 0.5) * 900 * a - 60 * a + 160 * a * a
                    bb = bb * max(0.0, 1 - a / 1.6)
                buf.add(X, Y, c, bb * 1.25 * (1 + 0.3 * np.sin(t * 5 + SL_R[3] * 20)), big=0.0, glow=0.1)
            # the crack when the 6 breaks its loop
            if 31.4 <= t < 32.3:
                a = t - 31.4
                cx6, cy6 = gcx + (LX + 0.40) * gr, gcy + 0.25 * gr
                n = 900
                aa = SL_R[0][:n] * 2 * np.pi; rr = (60 + 260 * SL_R[1][:n]) * a
                buf.add(cx6 + np.cos(aa) * rr, cy6 + np.sin(aa) * rr + 90 * a * a, (1.0, 0.95, 0.7), (1 - a / 0.9) * 1.2, glow=0.2)
                buf.add(np.array([cx6]), np.array([cy6]), (1, 1, 0.9), 70 * math.exp(-a * 6), big=1.0, glow=1.0)
            if now:
                stats["lens"] = now.replace(" ", "")

    # ---- the city: lens -> stream -> ring on the water -> half-formed mass -> outline -> lit gold
    if t >= 5.6:
        te = C_TE; dur = 1.6
        sx_ = gpose(5.6 + 1.2)[0] + C_SRC[:, 0] * gpose(6.8)[2]; sy_ = gpose(6.8)[1] + C_SRC[:, 1] * gpose(6.8)[2]
        ka = np.clip((t - te) / dur, 0, 1)
        th_arr = C_TH0 + 1.25 * (te + dur - 8.0)
        rx, ry = ring_xy(C_TH0 + 1.25 * (ta - 8.0))
        ax_, ay_ = ring_xy(th_arr)
        # falling stream (quadratic curve, bowed outwards)
        cxp = sx_ + C_SIDE * 160 + (ax_ - sx_) * 0.2; cyp = sy_ + 380
        e = ka ** 1.6
        stx = (1 - e) ** 2 * sx_ + 2 * (1 - e) * e * cxp + e * e * ax_
        sty = (1 - e) ** 2 * sy_ + 2 * (1 - e) * e * cyp + e * e * ay_
        onring = ka >= 1
        bx = np.where(onring, rx, stx); by = np.where(onring, ry, sty)
        kr = ss(C_TR, C_TR + 2.2, t)
        A = 44 * (1 - ss(11.6, 15.8, t)) + 2.0 * (1 - ss(15.8, 17, t))
        swirl = (1 - kr) * 0
        tx = C_X + C_NZ[:, 0] * A; ty = C_Y + C_NZ[:, 1] * A * 0.8
        x = bx + (tx - bx) * eo3(kr); y = by + (ty - by) * eo3(kr)
        vis = (t >= te).astype(np.float64)
        ice = np.array([0.35, 0.65, 1.0])
        lit = ss(C_LIT, C_LIT + 0.6, t)
        edge = (C_K == 1) | (C_K == 4)
        lit_col = np.where(edge[:, None], np.array([0.62, 0.80, 1.0]), np.where((C_K == 2)[:, None], np.array([1.0, 0.95, 0.85]), C_WCOL))
        lit_col = np.where((C_K == 3)[:, None], hue(0.11 + 0.5 * (C_R[4] > 0.5), 0.6, 1.0), lit_col)
        col = ice * (1 - lit[:, None]) + lit_col * lit[:, None]
        b0 = np.where(edge, np.where(C_BURJ, 0.6, 0.42), np.where(C_K == 2, 0.9, 0.42)) * C_DIM
        b = vis * b0 * (0.55 + 0.45 * ka) * (1 + 1.9 * lit * (C_K == 0) * (0.65 + 0.35 * np.sin(ta * 1.3 + C_R[5] * 40)))
        b = b * np.where(C_K == 3, 1.6 * lit + 0.4, 1)
        # countdown: a band of light runs up the tower on every tick; stuck: the city dims
        if 18.0 <= t < 28.6:
            ph = t - 18.0 - math.floor(t - 18.0)
            band = np.exp(-((C_HF - ph * 1.3) / 0.06) ** 2) * C_BURJ
            b = b * (1 + 2.2 * band)
            col = col * (1 - 0.5 * band[:, None]) + band[:, None] * 0.5 * np.array([1.0, 0.95, 0.8])
        if 28.6 <= t < 31.5:
            b = b * (0.55 + 0.15 * math.sin(t * 23))
        if t >= 32.7:                                   # celebration: the Burj runs through every colour
            rb = ss(32.7, 33.6, t) * C_BURJ
            rcol = hue(C_HF * 1.4 - t * 0.45, 0.65, 1.0)
            col = col * (1 - 0.65 * rb[:, None]) + rcol * 0.65 * rb[:, None]
            b = b * (1 + 0.4 * rb)
        bigc = 0.55 * (1 - ss(11.0, 15.8, t)) * kr + 0.3 * (1 - kr) * onring
        buf.add(x, y, col, b, big=bigc, glow=0.06 + 0.05 * (1 - kr))
        stats["city"] = f"{int(np.mean(ss(C_TR, C_TR + 2.2, t) * (A < 4)) * 100)}%"
        # star on the tip of the tower
        if t >= 17.9:
            a = t - 17.9
            sp = 1 + 0.25 * math.sin(ta * 4)
            n = 500; q = np.linspace(0, 2 * np.pi, 8, endpoint=False)
            rr = rng.random(n) ** 2 * 70 * min(1, a / 0.5) * sp; qq = q[rng.integers(0, 8, n)] + rng.normal(0, 0.03, n)
            buf.add(540 + np.cos(qq) * rr, 318 + np.sin(qq) * rr, (1.0, 0.92, 0.7), 0.7 * (1 - rr / 75), glow=0.15)
            buf.add(np.array([540.0]), np.array([318.0]), (1, 0.95, 0.85), (20 + 60 * math.exp(-a * 3)) * sp, big=1.0, glow=1.0)

    # ---- fireworks
    nsp = 0
    for s in SHELLS:
        if s.tl <= t <= s.end:
            nsp += s.draw(buf, t)
    # the 2027 shells
    if t >= FW_T - 0.85 and t < 40.5:
        for i in range(4):
            if t < FW_T:
                k = (t - FW_T + 0.85) / 0.85; e = 1 - (1 - k) ** 2
                buf.add(np.array([FW_X[i] + 0.0]), np.array([HY + (FW_Y - HY) * e]), (1, 0.9, 0.7), 3.0, big=0.5, glow=0.6)
                continue
            a = t - FW_T
            out = (1 - np.exp(-a * 7))[..., None] * FW_V[i]
            gk = ss(0.35 + 0.4 * FW_R[i], 1.4 + 0.4 * FW_R[i], a)             # gather into the digit
            jit = 26 * (1 - ss(0.8, 2.0, a))
            tgt = FW_P[i] + FW_NZ[i] * jit
            x = FW_X[i] + out[:, 0] + (tgt[:, 0] - out[:, 0]) * eo3(gk)
            y = FW_Y + out[:, 1] + (tgt[:, 1] - out[:, 1]) * eo3(gk)
            droop = np.maximum(a - 3.4 - 0.5 * FW_R[i], 0)
            y = y + 90 * droop * droop + 30 * droop
            fade = np.clip(1 - droop / 1.6, 0, 1)
            col = hue(FW_H[i] + 0.06 * np.sin(FW_R[i] * 12 + a * 2), 0.85 - 0.25 * gk, 1.0)
            b = (1.0 + 0.7 * np.sin(a * 6 + FW_R[i] * 30) ** 2) * fade * (1.9 - 0.5 * gk)
            buf.add(x, y, col, b, big=0.3 * (1 - gk), glow=0.1)
            if a < 0.35:
                buf.add(np.array([FW_X[i] + 0.0]), np.array([FW_Y + 0.0]), hue(FW_H[i], 0.4), 70 * (1 - a / 0.35) ** 2, big=1, glow=1)
    stats["sparks"] = f"{nsp:,}"

    # ---- jets and their smoke
    jets_draw = []
    if t >= JT0 - 0.6:
        for j in JETS:
            em = JT0 + (JT1 - JT0) * np.arange(NP_S) / NP_S            # when each puff was laid
            on = em <= t
            if on.any():
                age = np.maximum(t - em, 0)
                spread = 3 + 15 * (1 - np.exp(-age * 0.6))
                for q in range(6):
                    px = j["stroke"][:, 0] + j["nz"][:, q, 0] * spread + 5 * age
                    py = j["stroke"][:, 1] + j["nz"][:, q, 1] * spread - 2 * age
                    bb = on * (0.16 + 0.5 * np.exp(-age * 1.5)) * (1 - 0.3 * ss(46, 51, t))
                    buf.add(px, py, j["col"] * 0.85 + 0.15, bb, big=0.85, glow=0.3)
            pj = jet_at(j, t)
            if pj:
                jets_draw.append((pj, j["col"]))
                (px, py), th = pj
                buf.add(np.array([px - 22 * math.cos(th)]), np.array([py - 22 * math.sin(th)]), j["col"], 14, big=0.8, glow=0.8)

    # ---- anar fountains, then the finale text
    if t >= 33.0:
        anar(buf, t, 33.0, 0.7 if t < T_FS else 1.05)
    if fs:
        a = t - 44.4
        if a > 0:
            k = ss(0.2 + 1.2 * HNY_R, 1.8 + 1.2 * HNY_R, a)
            jit = 40 * (1 - ss(1.5, 3.4, a))
            tx = 540 + HNY_P[:, 0] + HNY_NZ[:, 0] * jit; ty = -150 + HNY_P[:, 1] + HNY_NZ[:, 1] * jit
            x = HNY_S[:, 0] + (tx - HNY_S[:, 0]) * eo3(k); y = HNY_S[:, 1] + (ty - HNY_S[:, 1]) * eo3(k)
            col = hue(0.95 + 0.25 * (HNY_P[:, 0] / 900) + 0.05 * np.sin(t * 2), 0.6, 1.0)
            buf.add(x, y, col, (1.0 + 0.8 * k) * (0.8 + 0.2 * np.sin(t * 4 + HNY_R * 30)), big=0.35 * (1 - k), glow=0.14)

    # ---- glow + tone
    buf.flush()
    fine = buf.fine.reshape(hh, W, 3); half = buf.half.reshape(hh // 2, W // 2, 3)
    g1 = cv2.GaussianBlur(half, (0, 0), 1.6)
    q = cv2.resize(half, (W // 4, hh // 4), interpolation=cv2.INTER_AREA)
    g2 = cv2.GaussianBlur(q, (0, 0), 6)
    g3 = cv2.GaussianBlur(cv2.resize(q, (W // 16, hh // 16), interpolation=cv2.INTER_AREA), (0, 0), 5)
    hdr = fine + cv2.resize(g1, (W, hh)) * 1.6 + cv2.resize(g2, (W, hh)) * 1.0 + cv2.resize(g3, (W, hh)) * 1.2

    # ---- jets (glossy bodies) on top of their smoke
    for ((px, py), th), col in jets_draw:
        c, s_ = math.cos(th), math.sin(th)
        pts = JET_SHAPE @ np.array([[c, s_], [-s_, c]]) * 1.2 + np.array([px, py + oy])
        cv2.fillPoly(hdr, [pts.astype(np.int32)], (0.55, 0.6, 0.7), lineType=cv2.LINE_AA)
        cv2.polylines(hdr, [pts.astype(np.int32)], True, (1.4, 1.5, 1.7), 1, lineType=cv2.LINE_AA)
        cv2.circle(hdr, (int(px + 8 * c), int(py + oy + 8 * s_)), 2, (2.5, 2.5, 2.8), -1, lineType=cv2.LINE_AA)

    # ---- water: the river keeps a rippling copy of the sky
    hz = HY + oy
    ys = np.arange(hz, hh, dtype=np.float32)
    dd = ys - hz
    src_y = np.clip(hz - dd * 0.98 - 1 - 1.5 * np.sin(dd * 0.18 + tau(t) * 2.2), 0, hz - 1)
    xs = np.arange(W, dtype=np.float32)
    off = (1.5 + dd * 0.014)[:, None] * np.sin(dd[:, None] * 0.11 + xs[None, :] * 0.01 + tau(t) * 2.5) + 1.2 * np.sin(dd[:, None] * 0.53 + tau(t) * 4)
    mapx = xs[None, :] + off; mapy = np.repeat(src_y[:, None], W, 1)
    refl = cv2.remap(hdr, mapx.astype(np.float32), mapy.astype(np.float32), cv2.INTER_LINEAR)
    att = (0.55 * np.exp(-dd / 700))[:, None, None] * np.array([0.75, 0.85, 1.05], np.float32)
    hdr[hz:] = hdr[hz:] * 0.6 + refl * att
    L = 1 - np.exp(-hdr * 1.3)
    img = 1 - (1 - BG[hh]) * (1 - L)

    # ---- camera
    z, rot, lx, ly = camera(t)
    M = cv2.getRotationMatrix2D((lx, ly + oy), rot, z)
    M[0, 2] += W / 2 - lx; M[1, 2] += hh / 2 - (ly + oy) - (0 if fs else 0)
    if fs:
        M[1, 2] = M[1, 2]
    img = cv2.warpAffine(img, M, (W, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.006, 0.010, 0.036))

    # ---- curtains and captions (screen space)
    draw_curtains(img, t, hh)
    for (a, b, txt, col), ci in zip(CAPS, CAPI):
        if a <= t < b:
            k = ss(a, a + len(txt) * 0.04, t)
            jit = (8 * math.sin(t * 97)) if (28.25 <= a < 31.5 and math.sin(t * 31) > 0.6) else 0
            put_cap(img, ci, W / 2, 96, k, col, op=1.0 - float(ss(b - 0.4, b, t)), jitter=jit)
    if t >= 48.6:
        put_cap(img, END2, W / 2, 1800, ss(48.6, 49.6, t), (0.85, 0.9, 1.0), glow=0.5)
    stats["scene"] = ("glasses" if t < 5.6 else "lenses open" if t < 8 else "city" if t < 18 else "countdown" if t < 28 else
                      "stuck" if t < 31.4 else "6 -> 7" if t < 32.7 else "fireworks" if t < 38.4 else "jets")
    return np.clip(img, 0, 1), stats, 1.0 if fs else 0.0


def frame(fi):
    t = fi / FPS
    sc, stats, fsk = scene(t)
    if fsk >= 1:
        out = sc
    else:
        out = np.zeros((H, W, 3), np.float32)
        out[:SH] = sc
        out[SH:] = VS.draw(t, fi, stats)[:H - SH]
        out[SH:SH + 2] = 0.08
    fade = min(1.0, (DUR - t) / 0.6, 0.15 + t / 0.5 * 0.85 if t < 0.5 else 1.0)
    return (out * fade * 255 + 0.5).astype(np.uint8)


if __name__ == "__main__":
    if sys.argv[1] == "still":
        for s in sys.argv[2:]:
            fi = int(float(s) * FPS)
            Image.fromarray(frame(fi)).save(f"ny_{float(s):05.1f}.png")
            print("saved", s)
    else:
        a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                              "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", out],
                             stdin=subprocess.PIPE)
        for fi in range(a, b):
            p.stdin.write(frame(fi).tobytes())
        p.stdin.close(); p.wait()
