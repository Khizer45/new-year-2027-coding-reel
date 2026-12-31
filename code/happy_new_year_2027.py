"""happy_new_year_2027.py - the whole New Year 2027 animation, made by code.

A pair of neon glasses gathers out of a swirl of particles with 2026 in the lenses. The lenses open and a city
pours out: a ring of light on the water rises into a blurry half-built mass, sharpens into a blue outline and lights
up gold, with a tall tower in the middle. The countdown runs 10 ... 00 inside the lenses, then gets stuck at 2026,
until the 6 breaks its loop and becomes a 7. Fireworks fill the sky, sparks gather into 2027, four jets write 2027
in coloured smoke, curtains open and HAPPY NEW YEAR forms over the city.

Needs: Python 3.10+,  pip install numpy pillow opencv-python
       ffmpeg on PATH to get one mp4 with the sound (without it you get the mp4 + a separate .wav)
Run:   python happy_new_year_2027.py                 (preview size, opens a window, saves an mp4 with music)
       python happy_new_year_2027.py --scale 1       (full 1080x1920, slower)
       python happy_new_year_2027.py --fps 15        (half the frames, twice as fast)
       python happy_new_year_2027.py --start 28 --end 34      (only one part)
       python happy_new_year_2027.py --still 49.5    (save one frame as a png)
       python happy_new_year_2027.py --no-sound      (picture only)
Sound: the music and every sound are made in this file with numpy (nothing is downloaded, no copyright issue).
       While frames are being made the window is silent (it is slower than real time). When it is done, the finished
       video loops in the window WITH sound (winsound on Windows, afplay on macOS, paplay/aplay on Linux).
Keys:  q or Esc closes the window (the frames made so far are still saved).
"""
import sys, os, math, time, argparse, shutil, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(description="Happy New Year 2027 - particle animation")
ap.add_argument("--scale", type=float, default=0.5, help="1 = 1080x1920, 0.5 = 540x960 (default, faster)")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--end", type=float, default=51.0)
ap.add_argument("--out", default="happy_new_year_2027.mp4")
ap.add_argument("--still", type=float, default=None, help="save the frame at this second as a png and stop")
ap.add_argument("--no-window", action="store_true", help="do not open a window, only save the video")
ap.add_argument("--no-sound", action="store_true", help="skip the music (picture only)")
ARGS = ap.parse_args()

W, H = 1080, 1920                 # the world is drawn in these units, whatever the output size
S = ARGS.scale
PW = max(64, int(round(W * S / 16)) * 16); S = PW / W
PH = int(round(H * S / 16)) * 16
FPS = ARGS.fps
DUR = 51.0
OYF = 320                         # world y = -320 at the top of the screen
HY = 960                          # horizon (world)
rng = np.random.default_rng(2027)

FONT_FILES = {
    "black": ["C:/Windows/Fonts/ariblk.ttf", "C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Black.ttf",
              "/Library/Fonts/Arial Black.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "bold": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "mono": ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf", "/System/Library/Fonts/Menlo.ttc",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf"],
}


def font(kind, size):
    """a font that exists on this computer (Windows, Mac or Linux), else Pillow's own"""
    for f in FONT_FILES[kind]:
        try:
            return ImageFont.truetype(f, int(size))
        except OSError:
            pass
    return ImageFont.load_default(int(size))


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
    """particles are splatted into a sharp buffer and a half-size glow buffer"""
    def __init__(self):
        self.fine = np.zeros(PH * PW * 3, np.float32)
        self.half = np.zeros((PH // 2) * (PW // 2) * 3, np.float32)
        self.xs, self.ys, self.ws, self.big, self.gl = [], [], [], [], []
        self.k = S ** 1.7                           # keeps the brightness the same at any size

    def add(self, x, y, rgb, b=1.0, big=0.0, glow=0.06):
        x = np.asarray(x, np.float64) * S; y = (np.asarray(y, np.float64) + OYF) * S
        b = np.broadcast_to(np.asarray(b, np.float64), x.shape)
        rgb = np.broadcast_to(np.asarray(rgb, np.float64), x.shape + (3,))
        m = (x > 1) & (x < PW - 2) & (y > 1) & (y < PH - 2) & (b > 0.003)
        if not m.any():
            return
        self.xs.append(x[m]); self.ys.append(y[m]); self.ws.append((rgb[m] * b[m, None] * self.k).astype(np.float32))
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
            base = ((y0 + dy) * PW + x0 + dx) * 3
            for c in range(3):
                idx.append(base + c); wt.append(wf[:, c] * ww)
        self.fine += np.bincount(np.concatenate(idx), np.concatenate(wt), minlength=self.fine.size).astype(np.float32)
        hb = ((y * 0.5).astype(np.int64) * (PW // 2) + (x * 0.5).astype(np.int64)) * 3
        wb = w * (bg[:, None] * 0.5 + gl[:, None]).astype(np.float32)
        self.half += np.bincount(np.concatenate([hb, hb + 1, hb + 2]), np.concatenate([wb[:, 0], wb[:, 1], wb[:, 2]]),
                                 minlength=self.half.size).astype(np.float32)
        self.xs, self.ys, self.ws, self.big, self.gl = [], [], [], [], []


# ================================================================== glyph points
_gcache = {}


def glyph_pts(s, size, n, kind="black", seed=0):
    """n points sampled from the pixels of text s (pixel offsets from its centre)"""
    key = (s, size, n, kind, seed)
    if key in _gcache:
        return _gcache[key]
    f = font(kind, size)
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
    return np.repeat(g[:, None, :], PW, 1)


hz_ = (HY + OYF) / H
BG = gradient(PH, [(0, (0.006, 0.010, 0.040)), (hz_ * 0.6, (0.012, 0.022, 0.075)), (hz_ - 0.01, (0.030, 0.050, 0.140)),
                   (hz_ + 0.005, (0.008, 0.016, 0.050)), (1, (0.004, 0.008, 0.028))])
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
    cw = int(CT_W * S)
    y, x = np.mgrid[0:PH, 0:cw].astype(np.float32)
    y /= S; x /= S
    r = np.random.default_rng(9)
    ph = np.zeros_like(x)
    for per, amp, sp in ((92, 1.0, 0.0), (37, 0.35, 1.3), (151, 0.6, 2.1)):
        ph += amp * np.cos(2 * np.pi * x / per + 0.7 * np.sin(y / 230 + sp) + sp)
    f = np.clip(0.5 + 0.32 * ph, 0, 1) ** 1.3
    sheen = np.exp(-((ph - 1.3) / 0.35) ** 2) * 0.45
    base = np.array([0.50, 0.03, 0.13], np.float32)
    tex = base * (0.12 + 0.88 * f)[..., None] + sheen[..., None] * np.array([1.0, 0.42, 0.55], np.float32)
    tex += (r.random((PH, cw)) * 0.015)[..., None]
    tex *= (0.65 + 0.35 * (1 - y / H))[..., None]
    return np.clip(tex, 0, 1).astype(np.float32)


CTEX = curtain_tex()


def draw_curtains(img, t):
    """red curtains close, then open on the whole city"""
    if t < 42.55 or t > 46.2:
        return
    close = float(ss(42.55, 43.2, t)); opn = float(ss(43.7, 45.9, t))
    half = PW / 2 + 26 * S
    w = int(half * close * (1 - opn))
    if w < 2:
        return
    cw = CTEX.shape[1]
    for side in (0, 1):
        cols = (np.arange(w) * min(2.0, max(1.0, half / max(w, 1) * 0.9))).astype(int) % cw
        tex = CTEX[:, cols]
        if side == 0:
            img[:, :w] = tex; edge = w
        else:
            img[:, PW - w:] = tex[:, ::-1]; edge = PW - w
        xs = np.arange(PW)[None, :]
        trim = np.exp(-((xs - edge) / (6.0 * S)) ** 2) + np.exp(-((xs - edge) / (26.0 * S)) ** 2) * 0.35
        img[:] = 1 - (1 - img) * (1 - np.clip(trim[..., None] * np.array([1.0, 0.78, 0.35]), 0, 1))
    vh = int(120 * S * (1 - opn))                      # the valance on top
    if vh > 2:
        img[:vh] = np.clip(np.concatenate([CTEX[:vh, :PW // 2]] * 3, 1)[:, :PW] * 1.1, 0, 1)
        img[max(0, vh - int(6 * S) - 1):vh] = np.array([1.0, 0.8, 0.4])


# ================================================================== captions
def cap_img(text, kind, size):
    f = font(kind, size)
    wd = int(f.getlength(text)) + 60
    im = Image.new("L", (wd, int(size * 2))); d = ImageDraw.Draw(im)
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
    m = m[:, :PW - x0]
    g = cv2.GaussianBlur(m, (0, 0), max(0.5, 7 * S)) * 0.9 * glow
    reg = img[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
    reg[:] = 1 - (1 - reg) * (1 - op * np.clip(m[..., None] * np.array(col) + g[..., None] * np.array(col) * 0.6, 0, 1))


CAPS = [(0.4, 5.4, "2026 ends inside these glasses", (1.0, 0.85, 0.95)),
        (5.8, 9.6, "Open the lenses... and a city pours out", (0.75, 0.88, 1.0)),
        (18.0, 21.0, "10 seconds to 2027", (1.0, 0.88, 0.6)),
        (28.25, 30.15, "Zero... but it's still 2026?", (1.0, 0.55, 0.5)),
        (30.15, 31.55, "2026 was stuck in a loop", (1.0, 0.55, 0.5)),
        (31.55, 33.6, "So the 6 broke its loop", (0.7, 1.0, 0.75))]
CAPI = [cap_img(c[2], "bold", (44 if len(c[2]) < 32 else 38) * S) for c in CAPS]
END2 = cap_img("while True: celebrate()", "mono", 36 * S)
HNY_N = 5200
HNY_P = glyph_pts("HAPPY NEW YEAR", 150, HNY_N, seed=5)
HNY_P *= 900 / (HNY_P[:, 0].max() - HNY_P[:, 0].min())
HNY_S = np.stack([rng.uniform(0, W, HNY_N), rng.uniform(-300, 900, HNY_N)], 1)
HNY_R = rng.random(HNY_N); HNY_NZ = rng.normal(0, 1, (HNY_N, 2))

# ================================================================== camera
CK = np.array([(0, 1.17, 540, 480), (5.5, 1.07, 540, 530), (8.2, 1.0, 540, 640), (12.0, 1.05, 540, 680), (16.0, 1.08, 540, 610),
               (18.0, 1.0, 540, 600), (27.8, 1.10, 540, 470), (29.4, 1.25, 560, 330), (31.0, 1.32, 610, 285), (32.4, 1.28, 600, 290),
               (33.2, 1.0, 540, 600), (35.0, 1.0, 540, 520), (38.4, 1.0, 530, 490), (41.5, 1.03, 560, 500), (43.2, 1.0, 540, 600),
               (43.3, 1.08, 540, 640), (46.0, 1.0, 540, 640), (51.0, 1.07, 540, 600)])


def camera(t):
    """zoom, rotation and the world point at the centre of the screen (smooth between keyframes)"""
    i = int(np.clip(np.searchsorted(CK[:, 0], t, side="right") - 1, 0, len(CK) - 2))
    u = float(ss(CK[i, 0], CK[i + 1, 0], t))
    z, lx, ly = CK[i, 1:] + (CK[i + 1, 1:] - CK[i, 1:]) * u
    rot = 0.5 * math.sin(t * 0.33) + 0.3 * math.sin(t * 0.19 + 1)
    shake = 0
    for tb in (32.75, 34.6 + 0.85):
        if tb < t < tb + 0.6:
            shake = 5 * (1 - (t - tb) / 0.6)
    m = 1.012                                        # never show past the edge of the drawn world
    lx = float(np.clip(lx, W / 2 / z * m, W - W / 2 / z * m))
    ly = float(np.clip(ly + OYF, H / 2 / z * m, H - H / 2 / z * m)) - OYF
    return z, rot, lx + shake * math.sin(t * 61), ly + shake * math.cos(t * 53)


# ================================================================== the frame
def scene(t):
    buf = Buf()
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
        anar(buf, t, 33.0, 0.7 + 0.35 * float(ss(43.3, 44.0, t)))
    if t > 44.4:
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
    fine = buf.fine.reshape(PH, PW, 3); half = buf.half.reshape(PH // 2, PW // 2, 3)
    g1 = cv2.GaussianBlur(half, (0, 0), max(0.4, 1.6 * S))
    q = cv2.resize(half, (PW // 4, PH // 4), interpolation=cv2.INTER_AREA)
    g2 = cv2.GaussianBlur(q, (0, 0), max(0.4, 6 * S))
    g3 = cv2.GaussianBlur(cv2.resize(q, (PW // 16, PH // 16), interpolation=cv2.INTER_AREA), (0, 0), max(0.4, 5 * S))
    hdr = fine + cv2.resize(g1, (PW, PH)) * 1.6 + cv2.resize(g2, (PW, PH)) * 1.0 + cv2.resize(g3, (PW, PH)) * 1.2

    # ---- jets (glossy bodies) on top of their smoke
    for ((px, py), th), col in jets_draw:
        c, s_ = math.cos(th), math.sin(th)
        pts = (JET_SHAPE @ np.array([[c, s_], [-s_, c]]) * 1.2 + np.array([px, py + OYF])) * S
        cv2.fillPoly(hdr, [np.round(pts).astype(np.int32)], (0.55, 0.6, 0.7), lineType=cv2.LINE_AA)
        cv2.polylines(hdr, [np.round(pts).astype(np.int32)], True, (1.4, 1.5, 1.7), 1, lineType=cv2.LINE_AA)

    # ---- water: the river keeps a rippling copy of the sky
    hz = int((HY + OYF) * S)
    dd = np.arange(PH - hz, dtype=np.float32) / S                  # depth below the horizon (world px)
    src_y = np.clip(hz - (dd * 0.98 + 1 + 1.5 * np.sin(dd * 0.18 + ta * 2.2)) * S, 0, hz - 1)
    xs = np.arange(PW, dtype=np.float32)
    off = ((1.5 + dd * 0.014)[:, None] * np.sin(dd[:, None] * 0.11 + xs[None, :] / S * 0.01 + ta * 2.5)
           + 1.2 * np.sin(dd[:, None] * 0.53 + ta * 4)) * S
    mapx = (xs[None, :] + off).astype(np.float32); mapy = np.repeat(src_y[:, None], PW, 1).astype(np.float32)
    refl = cv2.remap(hdr, mapx, mapy, cv2.INTER_LINEAR)
    att = (0.55 * np.exp(-dd / 700))[:, None, None] * np.array([0.75, 0.85, 1.05], np.float32)
    hdr[hz:] = hdr[hz:] * 0.6 + refl * att
    L = 1 - np.exp(-hdr * 1.3)
    img = 1 - (1 - BG) * (1 - L)

    # ---- camera
    z, rot, lx, ly = camera(t)
    M = cv2.getRotationMatrix2D((lx * S, (ly + OYF) * S), rot, z)
    M[0, 2] += PW / 2 - lx * S; M[1, 2] += PH / 2 - (ly + OYF) * S
    img = cv2.warpAffine(img, M, (PW, PH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.006, 0.010, 0.036))

    # ---- curtains and captions (screen space)
    draw_curtains(img, t)
    for (a, b, txt, col), ci in zip(CAPS, CAPI):
        if a <= t < b:
            k = ss(a, a + len(txt) * 0.04, t)
            jit = (8 * S * math.sin(t * 97)) if (28.25 <= a < 31.5 and math.sin(t * 31) > 0.6) else 0
            put_cap(img, ci, PW / 2, 170 * S, k, col, op=1.0 - float(ss(b - 0.4, b, t)), jitter=jit)
    if t >= 48.6:
        put_cap(img, END2, PW / 2, 1800 * S, ss(48.6, 49.6, t), (0.85, 0.9, 1.0), glow=0.5)
    return np.clip(img, 0, 1)


def frame(t):
    fade = min(1.0, (DUR - t) / 0.6, 0.15 + t / 0.5 * 0.85 if t < 0.5 else 1.0)
    return (scene(t) * fade * 255 + 0.5).astype(np.uint8)



# ================================================================== music and sound (numpy only, nothing is downloaded)
def make_audio(path, shells_in, t_start=0.0, t_end=51.0):
    """Writes a 44.1 kHz stereo wav that fits the scenes above: a quiet mysterious pad, music-box sparkles and the
    countdown ticks, the stuck loop (stutter + drone), the glass crack, then the drop: a shehnai-style melody,
    dhol, tanpura drone, fireworks (whistles, booms, crackle), anar fountains, jets, curtains and the crowd."""
    import wave
    SR = 44100
    DUR = 51.0
    N = int(SR * DUR); t = np.arange(N) / SR
    rng = np.random.default_rng(2027)


    def env(a, b, c, d):
        return np.clip((t - a) / (b - a + 1e-9), 0, 1) * np.clip((d - t) / (d - c + 1e-9), 0, 1)


    def ss(a, b, x):
        y = np.clip((x - a) / (b - a), 0, 1); return y * y * (3 - 2 * y)


    def filt(x, lo, hi):
        X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
        return np.fft.irfft(X / (1 + (f / hi) ** 4) * (1 - 1 / (1 + (f / max(lo, 1)) ** 4)), len(x))


    def conv(x, k):
        n = len(x) + len(k)
        return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(k, n), n)[:len(x)]


    def m2f(m):
        return 440 * 2 ** ((m - 69) / 12)


    def note(t0, m, dur, amp, decay=2.2, bright=0.3):
        idx = slice(int(t0 * SR), min(N, int((t0 + dur) * SR))); tt = t[idx] - t0
        f = m2f(m)
        s = np.sin(2 * np.pi * f * tt) + bright * np.sin(4 * np.pi * f * tt) * np.exp(-tt * 3) + 0.1 * np.sin(6 * np.pi * f * tt) * np.exp(-tt * 5)
        return idx, amp * s * np.minimum(tt / 0.005, 1) * np.exp(-tt * decay)


    noise = rng.normal(0, 1, N)
    DROP = 32.7

    # ------------------------------------------------------------------ before the drop: pad, sparkle, countdown
    pad = np.zeros(N)
    for m, det in ((50, 0), (57, 0.07), (62, -0.05), (65, 0.04), (69, -0.03)):
        for d in (-0.06, 0.06):
            pad += np.sin(2 * np.pi * m2f(m + det + d) * t + m) * 0.03
    pad = filt(pad, 60, 1800) * (ss(0, 3, t) * 0.8 + 0.5 * ss(10, 18, t)) * (1 - ss(27.6, 28.0, t)) * (1 + 0.3 * np.sin(t * 0.7))
    bell = np.zeros(N)
    scale = [74, 77, 79, 81, 84, 86, 89]
    for (a, b, step) in ((0.4, 5.0, 0.16), (5.6, 8.0, 0.08), (15.8, 18.4, 0.11)):
        for i in range(int((b - a) / step)):
            t0 = a + i * step
            m = scale[(i * 3 + (i // 4)) % len(scale)] + (12 if (a > 15 and i > 12) else 0)
            idx, s = note(t0, m, 1.6, 0.03 * rng.uniform(0.6, 1.0), 3.2, 0.1); bell[idx] += s
    idx, s = note(18.0, 98, 3.0, 0.12, 1.2, 0.1); bell[idx] += s                      # the star on the tower
    fx = np.zeros(N)
    fx += filt(noise, 2000, 9000) * env(0.2, 1.5, 3.8, 5.0) * 0.02                     # swirl shimmer
    fx += filt(noise, 400, 9000) * env(5.5, 5.7, 7.6, 8.4) * 0.05                      # the city pours out
    fx += filt(noise, 200, 3000) * env(8.0, 9.0, 10.2, 11.0) * 0.06 * (0.7 + 0.3 * np.sin(t * 8))   # ring swirl
    fx += filt(noise, 300, 6000) * ss(10.5, 15.8, t) * (1 - ss(15.8, 16.4, t)) * 0.05   # the mass rises
    for tk in (5.6,):
        idx, s = note(tk, 93, 1.5, 0.09, 2.5, 0.6); bell[idx] += s; idx, s = note(tk + 0.02, 100, 1.2, 0.05, 3, 0.4); bell[idx] += s
    # countdown: tick + deep pulse each second, riser into zero
    cd = np.zeros(N)
    for k in range(11):
        tk = 18.0 + k
        i0 = int(tk * SR); n = int(0.04 * SR)
        cd[i0:i0 + n] += rng.normal(0, 1, n) * np.exp(-np.arange(n) / SR * 160) * 0.18
        idx = slice(i0, min(N, i0 + int(0.9 * SR))); tt = t[idx] - tk
        cd[idx] += (0.22 + 0.03 * k) * np.sin(2 * np.pi * (58 * np.exp(-tt * 6) + 42) * tt) * np.exp(-tt * 4)
        if k < 10:
            idx, s = note(tk + 0.5, 81, 0.3, 0.025, 12, 0.2); cd[idx] += s          # the tock
    cd = filt(cd, 30, 9000)
    riser = filt(noise, 300, 5000) * ss(23, 27.95, t) ** 2 * (1 - ss(27.95, 28.0, t)) * 0.10
    riser += np.sin(2 * np.pi * (120 + 500 * ss(23, 28, t) ** 2) * t) * ss(24, 27.95, t) ** 2 * (1 - ss(27.95, 28.0, t)) * 0.04
    # stuck: stutter + drone
    stuck = np.zeros(N)
    drone = np.sin(2 * np.pi * 55 * t) * 0.10 + np.sin(2 * np.pi * 82.4 * t + 1) * 0.05
    stuck += drone * env(28.6, 29.2, 31.0, 31.45)
    for k in range(int((31.4 - 28.75) / 0.12)):
        tg = 28.75 + k * 0.12 + rng.uniform(0, 0.03)
        if rng.random() < 0.55:
            i0 = int(tg * SR); n = int(rng.uniform(0.02, 0.07) * SR)
            sq = np.sign(np.sin(2 * np.pi * rng.choice([220, 330, 440, 880]) * np.arange(n) / SR))
            stuck[i0:i0 + n] += sq * 0.05 * np.exp(-np.arange(n) / n * 2)
    # the crack, the riser, the drop
    crack = np.zeros(N)
    i0 = int(31.4 * SR); n = int(0.5 * SR)
    crack[i0:i0 + n] += filt(rng.normal(0, 1, N), 1500, 12000)[i0:i0 + n] * np.exp(-np.arange(n) / SR * 14) * 0.6
    for k in range(14):
        tc = 31.4 + rng.uniform(0, 0.25); idx, s = note(tc, rng.choice([96, 100, 103, 108]), 0.6, 0.05, 9, 0.8); crack[idx] += s
    crack += filt(noise, 400, 8000) * ss(31.6, 32.68, t) ** 2.5 * (1 - ss(32.68, 32.72, t)) * 0.14
    idx = slice(int(DROP * SR), int((DROP + 2.5) * SR)); tt = t[idx] - DROP
    crack[idx] += 0.55 * np.sin(2 * np.pi * (60 * np.exp(-tt * 2) + 35) * tt) * np.exp(-tt * 1.8)
    crack[idx] += filt(noise, 1000, 12000)[idx] * np.exp(-tt * 3) * 0.18                 # glass shatter

    # ------------------------------------------------------------------ after the drop: shehnai, dhol, drone
    SA = 72                                                    # Sa = C5
    KAFI = {"S": 0, "R": 2, "g": 3, "m": 5, "P": 7, "D": 9, "n": 10, "S'": 12, "R'": 14, "g'": 15, "m'": 17, "P'": 19}
    A = [("P", 1), ("D", .5), ("n", .5), ("S'", 2), ("n", .5), ("D", .5), ("P", 1), ("m", .5), ("P", .5), ("g", 1), ("R", 1), ("S", 2)]
    B = [("S", .5), ("R", .5), ("g", 1), ("m", 1), ("P", 2), ("D", .5), ("P", .5), ("m", .5), ("g", .5), ("R", 1), ("g", 1), ("S", 2)]
    C = [("P", .5), ("n", .5), ("S'", 1), ("R'", 1), ("g'", 2), ("R'", .5), ("S'", .5), ("n", .5), ("D", .5), ("P", 1), ("n", 1),
         ("S'", 4)]
    BEAT = 0.5
    mel = []
    tm = DROP + 0.05
    for ph in (A, B, C):
        for (sw, bt) in ph:
            mel.append((tm, SA + KAFI[sw], bt * BEAT)); tm += bt * BEAT
    mel_t = np.array([m[0] for m in mel]); mel_m = np.array([m[1] for m in mel], np.float64)
    seg = slice(int(DROP * SR), N); ts = t[seg]
    k = np.clip(np.searchsorted(mel_t, ts, side="right") - 1, 0, len(mel) - 1)
    # slide (meend) into each note over 70 ms
    prev = np.r_[mel_m[0], mel_m[:-1]][k]; cur = mel_m[k]
    g = np.clip((ts - mel_t[k]) / 0.07, 0, 1); g = g * g * (3 - 2 * g)
    pitch = prev + (cur - prev) * g
    vib = (0.12 + 0.18 * np.clip((ts - mel_t[k]) / 0.6, 0, 1)) * np.sin(2 * np.pi * 5.6 * ts)
    f0 = 440 * 2 ** ((pitch + vib - 69) / 12)
    phase = np.cumsum(2 * np.pi * f0 / SR)
    sh = np.zeros_like(ts)
    for h in range(1, 16):
        fh = f0 * h
        form = 0.35 + np.exp(-((fh - 1150) / 420) ** 2) * 1.4 + np.exp(-((fh - 2700) / 700) ** 2) * 0.9
        sh += np.sin(phase * h + h * 0.7) * form / h ** 0.55 * (fh < 9000)
    art = np.clip((ts - mel_t[k]) / 0.025, 0, 1) * (0.82 + 0.18 * np.exp(-(ts - mel_t[k]) * 6))
    breath = filt(np.r_[np.zeros(seg.start), rng.normal(0, 1, N - seg.start)], 1500, 6000)[seg] * 0.05
    shehnai = np.zeros(N)
    shehnai[seg] = (sh * art * 0.055 + breath * (0.6 + 0.4 * art)) * ss(DROP, DROP + 0.1, ts) * (1 - ss(50.0, 51.0, ts))
    shehnai = filt(shehnai, 250, 8000)
    # dhol (chaal), from the drop; bigger in the finale
    dhol = np.zeros(N)
    lo_k = int(0.45 * SR); tt = np.arange(lo_k) / SR
    LOW = np.sin(2 * np.pi * (75 * np.exp(-tt * 18) + 48) * tt) * np.exp(-tt * 7) + rng.normal(0, 1, lo_k) * np.exp(-tt * 90) * 0.3
    hi_k = int(0.12 * SR); tt = np.arange(hi_k) / SR
    HIGH = filt(np.r_[rng.normal(0, 1, hi_k), np.zeros(N - hi_k)], 1800, 7000)[:hi_k] * np.exp(-tt * 45) * 2.5 + np.sin(2 * np.pi * 420 * tt) * np.exp(-tt * 40) * 0.4
    lo_tr = np.zeros(N); hi_tr = np.zeros(N)
    b0 = DROP
    nb = int((50.6 - b0) / (2 * BEAT))
    for c in range(nb):
        base = b0 + c * 2 * BEAT
        for o, gg in ((0, 1.0), (0.75, 0.7), (1.5, 0.85)):
            i = int((base + o * BEAT) * SR); lo_tr[i] += gg
        for o in (0.5, 1.0, 1.25, 1.75):
            i = int((base + o * BEAT) * SR); hi_tr[i] += 0.6 + 0.4 * rng.random()
    dhol = conv(lo_tr, LOW) * 0.32 + conv(hi_tr, HIGH) * 0.10
    dhol *= ss(DROP, DROP + 0.05, t) * (0.85 + 0.25 * ss(43.6, 44, t)) * (1 - ss(42.6, 43.0, t) * (1 - ss(43.5, 43.7, t)) * 0.7) * (1 - ss(50.2, 51, t))
    tan = np.zeros(N)
    for m in (SA - 24, SA - 17, SA - 12, SA - 12.02):
        for h in range(1, 7):
            tan += np.sin(2 * np.pi * m2f(m) * h * t + h) / h ** 1.3 * 0.012
    tan = tan * (1 + 0.5 * np.sin(2 * np.pi * 0.25 * t)) * ss(DROP, DROP + 1.0, t) * (1 - ss(50, 51, t))

    # ------------------------------------------------------------------ fireworks
    shells = [[s.tl, s.tb, s.kind, s.bx] for s in shells_in]
    shells += [[33.75, 34.6, "big", 255], [33.75, 34.6, "big", 445], [33.75, 34.6, "big", 635], [33.75, 34.6, "big", 825]]
    boom_tr_l = np.zeros(N); boom_tr_r = np.zeros(N); crk = np.zeros(N); wh = np.zeros(N)
    bk = int(1.6 * SR); tt = np.arange(bk) / SR
    BOOM = filt(np.r_[rng.normal(0, 1, bk), np.zeros(SR)], 20, 260)[:bk] * np.exp(-tt * 3.2) * 3 + np.sin(2 * np.pi * (55 * np.exp(-tt * 3) + 30) * tt) * np.exp(-tt * 3.5) * 0.8
    BOOM[:200] *= np.linspace(0, 1, 200)
    for (tl, tb, kind, bx) in shells:
        gain = 1.6 if kind == "big" else (0.55 + 0.45 * rng.random())
        pan = np.clip(bx / 1080, 0, 1)
        i = int(tb * SR)
        if i < N:
            boom_tr_l[i] += gain * (1.2 - pan * 0.6); boom_tr_r[i] += gain * (0.6 + pan * 0.6)
        # whistle on the way up (not every rocket)
        if rng.random() < 0.55 or kind == "big":
            idx = slice(int(tl * SR), min(N, int(tb * SR))); tt2 = t[idx] - tl
            if len(tt2):
                fr = 700 + 1600 * np.clip(tt2 / max(tb - tl, 0.1), 0, 1) ** 1.5
                wh[idx] += np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.minimum(tt2 / 0.15, 1) * 0.022 * gain
        if kind in ("crackle", "willow", "big", "chrys"):
            a = tb + (0.7 if kind == "crackle" else 0.3)
            nn = 160 if kind == "crackle" else 70
            for c in rng.uniform(a, a + 1.6, nn):
                j = int(c * SR)
                if j + 40 < N:
                    crk[j:j + 40] += rng.normal(0, 1, 40) * np.exp(-np.arange(40) / 8) * rng.uniform(0.2, 1) * gain * 0.35
    boom_l = conv(boom_tr_l, BOOM) * 0.16; boom_r = conv(boom_tr_r, BOOM) * 0.16
    crk = filt(crk, 1500, 11000)
    wh = filt(wh, 500, 6000)
    anar = filt(noise, 2500, 11000) * ss(33.0, 34.0, t) * (0.03 + 0.03 * ss(43.6, 44.2, t)) * (1 - 0.6 * ss(42.6, 43.0, t) * (1 - ss(43.6, 44, t)))
    anar *= (1 - ss(50.2, 51, t))

    # ------------------------------------------------------------------ crowd, claps
    crowd = np.zeros(N)
    for v in range(40):
        fc = rng.uniform(400, 1600)
        b = filt(rng.normal(0, 1, N), fc * 0.7, fc * 1.4)
        am = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(1.5, 5) * t + rng.uniform(0, 6))
        crowd += b * am * rng.uniform(0.5, 1.0)
    crowd = crowd / np.abs(crowd).max()
    cw = ss(DROP + 0.2, DROP + 1.6, t) * 0.35 + ss(43.6, 44.4, t) * 0.45 - 0.25 * ss(46, 49, t)
    cw *= (1 - 0.7 * ss(42.6, 43.0, t) * (1 - ss(43.6, 43.9, t))) * (1 - ss(50.2, 51, t))
    crowd *= cw * 0.30
    woo = np.zeros(N)
    for tw in list(rng.uniform(33, 42, 6)) + list(rng.uniform(43.8, 49.5, 9)):
        idx = slice(int(tw * SR), min(N, int((tw + 0.7) * SR))); tt = t[idx] - tw
        f = rng.uniform(500, 900) * (1 + 0.4 * np.sin(np.pi * tt / 0.7))
        woo[idx] += np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * tt / 0.7) * 0.018
    claps = np.zeros(N)
    for tc in np.sort(rng.uniform(33.5, 50.5, 420)):
        j = int(tc * SR)
        if j + 400 < N:
            claps[j:j + 400] += rng.normal(0, 1, 400) * np.exp(-np.arange(400) / 60) * rng.uniform(0.3, 1)
    claps = filt(claps, 800, 6000) * 0.035 * (1 - 0.7 * ss(42.6, 43.0, t) * (1 - ss(43.6, 43.9, t))) * (1 - ss(50.2, 51, t))

    # ------------------------------------------------------------------ jets, curtains, typing
    jets = np.zeros(N)
    for k, tj in enumerate((39.0, 39.4, 39.9, 40.4)):
        d = (t - tj) / 1.6
        amp = np.exp(-d * d * 3)
        sweep = filt(noise * amp, 150, 1800 + 0 * k)
        jets += sweep * 0.10 + np.sin(2 * np.pi * (240 - 80 * np.tanh(d * 2)) * t) * amp * 0.02
    curt = filt(noise, 200, 2500) * (env(42.55, 42.8, 43.0, 43.25) + env(43.7, 44.2, 45.4, 45.9) * 0.8) * 0.06
    clicks = np.zeros(N)                       # no keyboard here (that is only in the VS Code reel)

    # ------------------------------------------------------------------ mix
    mono = pad + fx + cd + riser + stuck + crack + tan + anar + jets + curt + crowd + woo
    out = np.zeros((N, 2))
    out[:, 0] = mono + bell + shehnai + dhol + boom_l + crk + wh + claps + clicks
    out[:, 1] = mono + np.roll(bell, int(0.011 * SR)) + np.roll(shehnai, int(0.006 * SR)) * 0.96 + dhol + boom_r + np.roll(crk, 211) + np.roll(wh, 90) + np.roll(claps, 300) + np.roll(clicks, 90)
    for d, g in ((0.029, 0.32), (0.043, 0.28), (0.067, 0.24), (0.101, 0.2), (0.16, 0.15), (0.24, 0.1)):
        k = int(d * SR)
        out[k:, 0] += out[:-k, 1] * g * 0.5; out[k:, 1] += out[:-k, 0] * g * 0.5
    out *= np.clip((DUR - t) / 1.0, 0, 1)[:, None]
    pk = np.abs(out).max()
    out = np.tanh(out / pk * 1.3) / np.tanh(1.3) * 0.9
    a, b = int(t_start * SR), int(min(t_end, DUR) * SR)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((out[a:b] * 32767).astype(np.int16).tobytes())
    return path



def play_sound(wav):
    """play the wav while the finished video loops in the window, with no extra library:
    winsound on Windows, afplay on macOS, paplay / aplay on Linux. Returns something stop_sound() can stop."""
    try:
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return "winsound"
        for cmd in (["afplay", wav], ["paplay", wav], ["aplay", "-q", wav]):
            if shutil.which(cmd[0]):
                return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print("could not play the sound:", e)
    return False                                          # False = no player, do not try again


def stop_sound(player):
    if player == "winsound":
        import winsound
        winsound.PlaySound(None, 0)
    elif player:
        player.terminate()
    return None if player is not False else False


def main():
    if ARGS.still is not None:
        out = f"frame_{ARGS.still:05.1f}.png"
        Image.fromarray(frame(ARGS.still)).save(out)
        print("saved", out); return
    t0, t1 = max(0.0, ARGS.start), min(DUR, ARGS.end)
    frames = range(int(t0 * FPS), int(t1 * FPS))
    silent = ARGS.out if ARGS.no_sound else os.path.splitext(ARGS.out)[0] + "_silent.mp4"
    vw = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (PW, PH))
    win = "Happy New Year 2027  (q / Esc = close)"
    show = not ARGS.no_window
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        wh = 900; cv2.resizeWindow(win, int(wh * PW / PH), wh)
    print(f"making {len(frames)} frames at {PW}x{PH}, {FPS} fps -> {ARGS.out}")
    start = time.time(); stopped = False
    for n, fi in enumerate(frames):
        bgr = cv2.cvtColor(frame(fi / FPS), cv2.COLOR_RGB2BGR)
        vw.write(bgr)
        if show:
            cv2.imshow(win, bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                stopped = True; break
        if n % 15 == 0:
            el = time.time() - start; eta = el / (n + 1) * (len(frames) - n - 1)
            print(f"\r  {fi / FPS:5.1f}s   frame {n + 1}/{len(frames)}   about {eta / 60:4.1f} min left   ", end="", flush=True)
    vw.release()
    wav = None
    if not ARGS.no_sound:
        t_end = t0 + (n + 1) / FPS if stopped else t1
        print("\nmaking the music and sound (numpy) ...")
        wav = make_audio(os.path.splitext(ARGS.out)[0] + ".wav", SHELLS, t0, t_end)
        print(f"saved {wav}")
        if shutil.which("ffmpeg"):                    # put the sound on the video (and make it H.264 for phones)
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", wav, "-map", "0:v", "-map", "1:a",
                                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                                "-shortest", "-movflags", "+faststart", ARGS.out])
            if r.returncode == 0:
                os.remove(silent)
                print(f"saved {ARGS.out}  (video + sound)")
            else:
                print(f"ffmpeg failed - the video is {silent} and the sound is {wav}")
        else:
            print(f"ffmpeg not found, so the sound is a separate file: {wav}\n"
                  f"the video (no sound) is {silent}. Install ffmpeg (see README) to get one mp4 with sound.")
    else:
        print(f"\nsaved {ARGS.out}")
    if show and not stopped:                          # play the finished video (with sound) until q / Esc
        cap = cv2.VideoCapture(silent if os.path.exists(silent) else ARGS.out)
        player = None
        while True:
            ok, img = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0); player = stop_sound(player); continue
            if player is None and wav:
                player = play_sound(wav)
            cv2.imshow(win, img)
            key = cv2.waitKey(int(1000 / FPS)) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        cap.release()
        stop_sound(player)
    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
