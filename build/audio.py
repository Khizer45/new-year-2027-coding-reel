"""Music + sound for new_year_2027 (numpy only, 51 s). Nothing is downloaded.
0-28 s   a quiet mysterious pad, music-box sparkle while the glasses and the city build, a tick and a deep pulse on every
         second of the countdown, a riser into zero.
28-31 s  the expected hit never comes: silence, a stuck digital stutter (the loop), a low drone.
31.4 s   a glass crack as the 6 breaks its loop, a riser, then at 32.7 the drop:
         a shehnai-style melody (additive synth: double-reed harmonics, nasal formants, vibrato and slides), dhol,
         a tanpura drone, fireworks (launch whistles, booms, crackle), anar fountains hissing, crowd cheering and clapping,
         four jets flying past, curtains, and a big cheer when the curtains open.
   python audio.py mix.wav        (reads typing_times.json and shells.json next to it)
"""
import numpy as np, wave, sys, json, os
SR = 44100
DUR = 51.0
N = int(SR * DUR); t = np.arange(N) / SR
rng = np.random.default_rng(2027)
HERE = os.path.dirname(os.path.abspath(__file__))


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
shells = json.load(open(os.path.join(HERE, "shells.json")))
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
clicks = np.zeros(N); cl = int(0.018 * SR)
for tc in json.load(open(os.path.join(HERE, "typing_times.json"))):
    i = int(tc * SR)
    if i + cl < N:
        clicks[i:i + cl] += rng.normal(0, 1, cl) * np.exp(-np.arange(cl) / SR * 320) * rng.uniform(0.4, 1.0)
for tc in np.arange(42.0, 42.48, 1 / 60):
    i = int(tc * SR); clicks[i:i + cl] += rng.normal(0, 1, cl) * np.exp(-np.arange(cl) / SR * 320) * 0.7
i = int(42.6 * SR); clicks[i:i + cl] += rng.normal(0, 1, cl) * np.exp(-np.arange(cl) / SR * 200) * 1.6
clicks = filt(clicks, 1500, 9000); clicks = clicks / (np.abs(clicks).max() + 1e-9) * 0.05
clicks *= 1 - 0.75 * ss(DROP, DROP + 0.3, t)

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
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((out * 32767).astype(np.int16).tobytes())
for a, b in ((0, 18), (18, 28), (28.2, 31.3), (33, 42), (44, 50)):
    s = slice(int(a * SR), int(b * SR))
    print(f"{a:5.1f}-{b:5.1f}s  rms {20 * np.log10(np.sqrt((out[s] ** 2).mean()) + 1e-9):6.1f} dB")
