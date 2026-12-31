"""new_year_2027.py - one city, one pair of glasses, one stubborn year."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1080, 1920
rng = np.random.default_rng(2027)
sky = np.zeros((H, W, 3), np.float32)


def glow(x, y, rgb, b=1.0):
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    px, py = x[ok].astype(int), y[ok].astype(int)
    np.add.at(sky, (py, px), np.outer(b * np.ones(ok.sum()), rgb))


def shape(text, size, cx, cy, n):
    """sample n particles from the pixels of a text"""
    im = Image.new("L", (W, 400)); d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size)
    d.text((W / 2, 200), text, font=font, fill=255, anchor="mm")
    ys, xs = np.nonzero(np.asarray(im) > 128)
    k = rng.integers(0, len(xs), n)
    return xs[k] - W / 2 + cx, ys[k] - 200 + cy


# ---------- 1. the night sky
sx, sy = rng.uniform(0, W, 3000), rng.uniform(0, H * 0.75, 3000)
glow(sx, sy, (0.6, 0.7, 1.0), 0.5)

# ---------- 2. a pair of glasses, made of light
def glasses(cx, cy, r):
    a = rng.uniform(0, 2 * np.pi, 9000)
    for side in (-1, 1):
        lx = cx + side * r * 1.15 + r * np.cos(a)
        glow(lx, cy + r * 0.82 * np.sin(a), (1.0, 0.3, 0.9), 0.9)
    s = rng.uniform(-0.25, 0.25, 900)
    glow(cx + s * r, cy - r * 0.3 - 30 * (0.06 - s * s), (0.3, 0.9, 1.0))


glasses(540, 300, 140)

# ---------- 3. the lenses open and the city pours out
def burj(cx, base, h):
    y = rng.uniform(0, 1, 30000)
    half = 46 * (1 - y) ** 1.6 + 3              # it narrows step by step
    half *= 1 - 0.12 * (np.floor(y * 9) % 2)
    x = cx + rng.uniform(-1, 1, y.size) * half
    glow(x, base - y * h, (1.0, 0.75, 0.35), 0.6)
    tip = base - h - rng.uniform(0, 90, 400)
    glow(np.full(400, cx), tip, (1.0, 1.0, 0.9), 2.0)


def skyline(base):
    for x0 in range(0, W, 60):
        bh = rng.uniform(80, 330)
        wx = rng.uniform(x0 + 6, x0 + 54, 700)
        wy = rng.uniform(base - bh, base, 700)
        lit = (0.4, 0.7, 1.0) if x0 % 120 else (1.0, 0.8, 0.4)
        glow(wx, wy, lit, 0.5)


skyline(1540); burj(540, 1540, 820)

# ---------- 4. countdown, inside the lenses
year = 2026
for t in range(10, -1, -1):
    print(f"T-{t:02d}", end="  ", flush=True)

# ---------- 5. the twist: 2026 is stuck in a loop
def break_the_loop(y):
    """a 6 is a 7 that hasn't opened up yet"""
    print(f"\nstill {y}... the 6 breaks its loop")
    return y + 1


while year == 2026:
    year = break_the_loop(year)

# ---------- 6. fireworks that spell the new year
def shell(cx, cy, hue, n=1400):
    a = rng.uniform(0, 2 * np.pi, n); r = rng.power(0.5, n) * 160
    col = np.sin(hue + np.array([0.0, 2.1, 4.2])) * 0.5 + 0.5
    glow(cx + r * np.cos(a), cy + r * np.sin(a) + r * r / 900, col, 0.8)


for i in range(14):
    shell(rng.uniform(100, 980), rng.uniform(150, 760), i * 0.9)
x, y = shape(str(year), 260, 540, 560, 9000)
glow(x, y, (1.0, 0.85, 0.5), 1.2)

# ---------- 7. jets write 2027 in coloured smoke
for k, digit in enumerate(str(year)):
    x, y = shape(digit, 200, 240 + k * 200, 900, 5000)
    hue = [(1, .2, .4), (1, .8, .1), (.2, 1, .5), (.3, .5, 1)][k]
    puff = rng.normal(0, 6, (2, x.size))
    glow(x + puff[0], y + puff[1], hue, 0.35)

# ---------- 8. pull the curtain
if __name__ == "__main__":
    water = sky[1160:1540][::-1] * 0.45   # the river copies the sky
    sky[1540:1920] += water
    img = np.clip(1 - np.exp(-sky * 1.6), 0, 1)
    out = Image.fromarray((img * 255).astype(np.uint8))
    out.save("happy_new_year_2027.png")
    print(f"happy new year {year}  |  saved happy_new_year_2027.png")
