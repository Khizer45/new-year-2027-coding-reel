"""Bottom pane: a VS Code window (1080 x 640) where live/new_year_2027.py is typed live."""
import os, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
# Fonts live in the fonts/ folder of this repo (see README). Set NY_FONTS to use another folder.
F = os.path.join(os.environ.get("NY_FONTS", os.path.join(HERE, "..", "fonts")), "")
W, CH = 1080, 640
_FALLBACK_MONO = ["C:/Windows/Fonts/consola.ttf", "/System/Library/Fonts/Menlo.ttc",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf"]
_FALLBACK_SANS = ["C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"]
_warned = set()


def font_path(*names):
    """first file that exists among fonts/<name>; if none, a system font (with a warning)"""
    for n in names:
        if os.path.exists(F + n):
            return F + n
    if names[0] not in _warned:
        _warned.add(names[0])
        print(f"[fonts] {names[0]} not found in {F} - using a fallback font (see README, 'Fonts')")
    for p in (_FALLBACK_SANS if names[0].startswith(("mont", "inter")) else _FALLBACK_MONO):
        try:
            ImageFont.truetype(p, 10); return p
        except OSError:
            pass
    return None


def tf(path, size):
    return ImageFont.truetype(path, int(size)) if path else ImageFont.load_default(int(size))


def vf(name, size, var=None):
    """JetBrains Mono: a variable font (jbm.ttf) or static files (jbm.ttf + jbm-bold.ttf)"""
    if var == "Bold" and os.path.exists(F + "jbm-bold.ttf"):
        return tf(F + "jbm-bold.ttf", size)
    f = tf(font_path(name), size)
    if var:
        try:
            f.set_variation_by_name(var)
        except Exception:
            pass        # static font: no variations, keep it as it is
    return f


codef = vf("jbm.ttf", 16, "Regular"); codeb = vf("jbm.ttf", 16, "Bold"); termf = vf("jbm.ttf", 14, "Regular")
ui = tf(font_path("inter-regular.ttf", "Inter-Regular.otf"), 13); uib = tf(font_path("inter-semibold.ttf", "Inter-SemiBold.otf"), 12)
_ic = font_path("codicon.ttf")
ic = tf(_ic, 16); ic20 = tf(_ic, 22); ic14 = tf(_ic, 14)
I = {k: chr(int(v, 16)) for k, v in dict(files='eaf0', search='ea6d', scm='ea68', debug='eb91', ext='eae6', account='eb99',
     gear='eb51', chd='eab4', chr='eab6', close='ea76', method='ea8c', cls='eb5b', var='ea88', folder='ea83', code='eae9',
     media='eaea', md='eb1d', play='eb2c', bell='eaa2', err='ea87', warn='ea6c', branch='ec6f', remote='eb3a', term='ea85',
     add='ea60', trash='ea81', split='eb56', ell='ea7c', dot='ea71', min='eaba', max='eab9', x='eab8', lay='ebf3', copilot='ec1e',
     sync='ea77', check='eab2').items()}
CW_ = codef.getlength("M"); LH = 21
TB, AB, SB, TABY, BCY, CODEY, PANY, STY = 30, 44, 214, 62, 82, 86, 520, 618
GUT = SB + 52
MINI = W - 58

CODE = open(os.path.join(HERE, "live", "new_year_2027.py")).read().rstrip("\n").split("\n")
NL = len(CODE)
C = dict(kw="#C586C0", kw2="#569CD6", fn="#DCDCAA", cls="#4EC9B0", str="#CE9178", num="#B5CEA8", com="#6A9955", var="#9CDCFE", op="#D4D4D4")
KW = {"import", "from", "return", "for", "in", "if", "else", "while", "with", "as", "and", "or", "not"}
KW2 = {"def", "class", "lambda", "True", "False", "None", "self"}
BR = ["#FFD700", "#DA70D6", "#179FFF"]


def tokenize(lines):
    out = []; depth = 0; doc = False
    for ln in lines:
        if doc or ln.lstrip().startswith('"""'):
            out.append([(ln, C["str"])])
            if ln.count('"""') == 1:
                doc = not doc
            continue
        toks = []; prev = ""
        for m in re.finditer(r'#.*|f?"[^"]*"|\'[^\']*\'|\d+\.?\d*|[A-Za-z_]\w*|\s+|.', ln):
            t = m.group(0)
            if t.startswith("#"): col = C["com"]
            elif t[0] in "\"'" or (t[0] == "f" and len(t) > 1 and t[1] == '"'): col = C["str"]
            elif t[0].isdigit(): col = C["num"]
            elif t[0].isalpha() or t[0] == "_":
                rest = ln[m.end():]
                if t in KW: col = C["kw"]
                elif t in KW2: col = C["kw2"]
                elif prev == "def" or rest.startswith("("): col = C["fn"]
                elif prev == "class" or t in ("np", "Image", "ImageDraw", "math"): col = C["cls"]
                elif t.isupper(): col = C["kw2"]
                else: col = C["var"]
                prev = t
            elif t in "([{": col = BR[depth % 3]; depth += 1
            elif t in ")]}": depth = max(0, depth - 1); col = BR[depth % 3]
            else: col = C["op"]
            toks.append((t, col))
        out.append(toks)
    return out


TOK = tokenize(CODE)


def find(prefix):
    return next(i for i, l in enumerate(CODE) if l.startswith(prefix))


# chunk -> time window, so each part is typed just before it shows up on top
BOUNDS = [0, find("# ---------- 1"), find("# ---------- 2"), find("# ---------- 3"), find("# ---------- 4"), find("# ---------- 5"),
          find("# ---------- 6"), find("# ---------- 7"), find("# ---------- 8"), NL]
TIMES = [(0.3, 3.2), (3.2, 4.0), (4.0, 7.4), (7.4, 16.4), (16.4, 18.6), (27.6, 31.4), (32.0, 36.2), (36.2, 39.4), (39.4, 41.7)]
SLOW = {i for i, l in enumerate(CODE) if "a 6 is a 7" in l or "def break_the_loop" in l or "year = break_the_loop" in l}
char_t = []; line_done = np.zeros(NL)
for (a, b), (t0, t1) in zip(zip(BOUNDS[:-1], BOUNDS[1:]), TIMES):
    items = []
    for i in range(a, b):
        ln = CODE[i]; ind = len(ln) - len(ln.lstrip())
        items.append((i, ind, ln[ind:], 3.0 if i in SLOW else 1.0))
    total = sum(len(body) * wl + 3 for (_, _, body, wl) in items)
    dt = (t1 - t0) / max(total, 1); t = t0
    for (i, ind, body, wl) in items:
        for k, ch in enumerate(body):
            char_t.append((t, i, ind + k + 1, ch)); t += dt * wl
        t += dt * 3; line_done[i] = t
char_arr = np.array([c[0] for c in char_t]); char_line = np.array([c[1] for c in char_t]); char_col = np.array([c[2] for c in char_t])
json_times = [float(x) for x in char_arr]


def state(t):
    n = int(np.searchsorted(char_arr, t, side="right"))
    if n == 0:
        return 0, 0, 0
    ln, col = int(char_line[n - 1]), int(char_col[n - 1])
    if t >= line_done[ln] and ln + 1 < NL:
        ln += 1; col = len(CODE[ln]) - len(CODE[ln].lstrip())
    return n, ln, col


def shown(t, i, cl, cc):
    if i < cl:
        return len(CODE[i])
    if i == cl:
        return cc
    return -1


VOCAB = sorted(set(re.findall(r"[A-Za-z_]\w{3,}", "\n".join(CODE))))


def chrome():
    im = Image.new("RGB", (W, CH), "#1e1e1e"); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, TB), fill="#3c3c3c")
    x = 12
    for m in ["File", "Edit", "Selection", "View", "Go", "Run", "Terminal", "Help"]:
        d.text((x, TB / 2), m, font=ui, fill="#cccccc", anchor="lm"); x += ui.getlength(m) + 14
    d.rectangle((560, 6, 860, TB - 6), fill="#2b2b2b")
    d.text((650, TB / 2), I['search'], font=ic14, fill="#cccccc", anchor="mm")
    d.text((664, TB / 2), "new-year-2027", font=ui, fill="#cccccc", anchor="lm")
    for k, n in enumerate(["min", "max", "x"]):
        d.text((W - 110 + k * 40, TB / 2), I[n], font=ic, fill="#cccccc", anchor="mm")
    d.rectangle((0, TB, AB, STY), fill="#333333")
    for k, n in enumerate(["files", "search", "scm", "debug", "ext", "copilot"]):
        d.text((AB / 2, TB + 24 + k * 44), I[n], font=ic20, fill="#ffffff" if k == 0 else "#858585", anchor="mm")
    d.rectangle((0, TB + 4, 2, TB + 44), fill="#ffffff")
    d.text((AB / 2, STY - 58), I['account'], font=ic20, fill="#858585", anchor="mm")
    d.text((AB / 2, STY - 22), I['gear'], font=ic20, fill="#858585", anchor="mm")
    d.rectangle((AB, TB, SB, STY), fill="#252526")
    d.text((AB + 14, TB + 16), "EXPLORER", font=uib, fill="#bbbbbb", anchor="lm")
    y = TB + 38
    d.text((AB + 6, y), I['chd'], font=ic, fill="#cccccc", anchor="lm"); d.text((AB + 24, y), "NEW-YEAR-2027", font=uib, fill="#cccccc", anchor="lm")
    tree = [(1, "chd", "assets", "#cccccc", 0), (2, "media", "skyline.png", "#a074c4", 0),
            (1, "chd", "live", "#cccccc", 0), (2, "code", "new_year_2027.py", "#3b8eea", 1), (1, "code", "film.py", "#3b8eea", 0),
            (1, "code", "vscode_pane.py", "#3b8eea", 0), (1, "code", "audio.py", "#3b8eea", 0), (1, "md", "notes.txt", "#cccccc", 0)]
    for (lvl, icn, name, col, act) in tree:
        y += 21
        if act:
            d.rectangle((AB, y - 10, SB, y + 10), fill="#37373d"); d.rectangle((AB, y - 10, AB + 1, y + 10), fill="#007fd4")
        xx = AB + 6 + lvl * 12
        d.text((xx, y), I[icn], font=ic, fill=col, anchor="lm"); d.text((xx + 19, y), name, font=ui, fill="#e8e8e8" if act else "#cccccc", anchor="lm")
    d.rectangle((SB, TB, W, TABY), fill="#252526")
    d.rectangle((SB, TB, SB + 200, TABY), fill="#1e1e1e")
    d.text((SB + 12, (TB + TABY) / 2), I['code'], font=ic, fill="#3b8eea", anchor="lm")
    d.text((SB + 32, (TB + TABY) / 2), "new_year_2027.py", font=ui, fill="#ffffff", anchor="lm")
    d.rectangle((SB + 196, TB, SB + 296, TABY), fill="#2d2d2d")
    d.text((SB + 208, (TB + TABY) / 2), I['code'], font=ic, fill="#3b8eea", anchor="lm")
    d.text((SB + 228, (TB + TABY) / 2), "film.py", font=ui, fill="#969696", anchor="lm")
    for k, n in enumerate(["play", "split", "ell"]):
        d.text((W - 70 + k * 24, (TB + TABY) / 2), I[n], font=ic, fill="#cccccc", anchor="mm")
    d.text((SB + 14, (TABY + BCY) / 2), "live  ›  new_year_2027.py  ›  ...", font=ui, fill="#a9a9a9", anchor="lm")
    d.rectangle((SB, PANY, W, STY), fill="#1e1e1e"); d.line((SB, PANY, W, PANY), fill="#414141")
    x = SB + 14
    for n in ["PROBLEMS", "OUTPUT", "DEBUG CONSOLE", "TERMINAL", "PORTS"]:
        d.text((x, PANY + 14), n, font=uib, fill="#e7e7e7" if n == "TERMINAL" else "#969696", anchor="lm")
        if n == "TERMINAL":
            d.line((x, PANY + 25, x + uib.getlength(n), PANY + 25), fill="#e7e7e7")
        x += uib.getlength(n) + 20
    d.text((W - 150, PANY + 14), I['term'], font=ic14, fill="#cccccc", anchor="mm")
    d.text((W - 138, PANY + 14), "powershell", font=ui, fill="#cccccc", anchor="lm")
    for k, n in enumerate(["add", "trash", "close"]):
        d.text((W - 54 + k * 18, PANY + 14), I[n], font=ic14, fill="#cccccc", anchor="mm")
    d.rectangle((0, STY, W, CH), fill="#007acc"); d.rectangle((0, STY, 30, CH), fill="#16825d")
    my = (STY + CH) / 2
    d.text((15, my), I['remote'], font=ic14, fill="white", anchor="mm")
    d.text((40, my), I['branch'], font=ic14, fill="white", anchor="lm"); d.text((57, my), "main", font=ui, fill="white", anchor="lm")
    d.text((96, my), I['err'], font=ic14, fill="white", anchor="lm"); d.text((113, my), "0", font=ui, fill="white", anchor="lm")
    d.text((126, my), I['warn'], font=ic14, fill="white", anchor="lm"); d.text((143, my), "0", font=ui, fill="white", anchor="lm")
    xr = W - 30
    d.text((W - 14, my), I['bell'], font=ic14, fill="white", anchor="mm")
    for r in reversed(["Spaces: 4", "UTF-8", "CRLF", "{ } Python", "3.12.4 64-bit"]):
        xr -= ui.getlength(r) + 14; d.text((xr, my), r, font=ui, fill="white", anchor="lm")
    return np.asarray(im).copy(), xr


CHROME, LNX = chrome()


def draw(t, fi, stats):
    im = Image.fromarray(CHROME.copy()); d = ImageDraw.Draw(im)
    n, cl, cc = state(t)
    tg = [max(0, state(t - k * 0.05)[1] - 15) for k in range(6)]
    top = float(np.mean(tg)); t0 = int(top); fy = (top - t0) * LH
    yb = CODEY + 4 - fy
    for i in range(t0, min(NL, t0 + 22)):
        k = shown(t, i, cl, cc)
        if k < 0:
            break
        y = yb + (i - t0) * LH
        if y < CODEY - LH + 4 or y > PANY - 6:
            continue
        if i == cl:
            d.rectangle((GUT - 4, y - 2, MINI - 6, y + LH - 4), fill="#262626", outline="#2a2a2a")
        d.text((GUT - 10, y + 8), str(i + 1), font=codef, fill="#c6c6c6" if i == cl else "#6e7681", anchor="rm")
        ind = len(CODE[i]) - len(CODE[i].lstrip())
        for gx in range(0, ind, 4):
            d.line((GUT + gx * CW_, y - 3, GUT + gx * CW_, y + LH - 3), fill="#404040")
        s = CODE[i][:k]; x = GUT; pos = 0
        for (tok, col) in TOK[i]:
            if pos >= len(s):
                break
            part = tok[:len(s) - pos]
            if part.strip():
                d.text((x, y + 8), part, font=codef, fill=col, anchor="lm")
            x += codef.getlength(part); pos += len(tok)
    # cursor + suggestion popup
    cy = yb + (cl - t0) * LH; cx = GUT + codef.getlength(CODE[cl][:cc])
    typing = n and t - char_arr[n - 1] < 0.3
    if typing or int(t * 2.2) % 2 == 0:
        d.rectangle((cx, cy - 1, cx + 2, cy + LH - 5), fill="#aeafad")
    if typing and cy < PANY - 130:
        m = re.search(r"([A-Za-z_]\w*)$", CODE[cl][:cc])
        if m:
            pre = m.group(1)
            full = re.match(r"[A-Za-z_]\w*", CODE[cl][m.start():]).group(0)
            if len(full) >= 5 and 2 <= len(pre) < len(full) and hash(full) % 3 != 0:
                attr = m.start() > 0 and CODE[cl][m.start() - 1] == "."
                cands = [full] + [v for v in VOCAB if v != full and v.lower().startswith(pre[0].lower())][:3]
                bx, by = cx - codef.getlength(pre) - 22, cy + LH
                bw = 300; bh = len(cands) * 21 + 6
                d.rectangle((bx, by, bx + bw, by + bh), fill="#252526", outline="#454545")
                for j, cnd in enumerate(cands):
                    yy = by + 3 + j * 21
                    if j == 0:
                        d.rectangle((bx + 1, yy, bx + bw - 1, yy + 21), fill="#04395e")
                    icn, icol = ("method", "#b180d7") if attr else (("cls", "#ee9d28") if cnd[0].isupper() else ("var", "#75beff"))
                    d.text((bx + 13, yy + 10), I[icn], font=ic14, fill=icol, anchor="mm")
                    d.text((bx + 28, yy + 10), cnd[:len(pre)], font=codeb, fill="#2aaaff", anchor="lm")
                    d.text((bx + 28 + codeb.getlength(cnd[:len(pre)]), yy + 10), cnd[len(pre):], font=codef, fill="#d4d4d4", anchor="lm")
    # minimap
    for i in range(0, min(NL, cl + 1)):
        kk = len(CODE[i]) if i < cl else cc
        y = CODEY + 4 + i * 3; x = MINI; pos = 0
        for (tok, col) in TOK[i]:
            if pos >= kk: break
            part = tok[:kk - pos]
            if part.strip():
                d.line((x, y, x + len(part) * 0.6, y), fill=col, width=2)
            x += len(part) * 0.6; pos += len(tok)
    d.rectangle((MINI - 2, CODEY + 4 + t0 * 3 - 2, W - 4, CODEY + 4 + (t0 + 20) * 3), outline="#3a3a3a")
    d.text((SB + 182, (TB + TABY) / 2), I['dot'] if typing else I['close'], font=ic14, fill="#ffffff", anchor="mm")
    d.text((LNX - 120, (STY + CH) / 2), f"Ln {cl + 1}, Col {cc + 1}", font=ui, fill="white", anchor="lm")
    # terminal (live render log, the countdown, the stuck loop, then the real run)
    ps = "PS E:\\new-year-2027> "
    cmd = "python live/new_year_2027.py --live"
    lines = [(ps + cmd[:int(max(0, t - 0.2) * 40)], "#cccccc")]
    if 1.2 < t < 18.0 or 32.6 < t < 42.0:
        lines.append((f"  frame {fi:04d}/1530   {t:5.1f}s   scene: {stats.get('scene', '')}", "#4ec9b0"))
        parts = [f"{k} {v}" for k, v in stats.items() if k != "scene"]
        lines.append(("  " + "   ".join(parts), "#cccccc"))
    elif 18.0 <= t < 28.0:
        n = int(t - 18.0)
        lines.append(("  " + "  ".join(f"T-{10 - k:02d}" for k in range(n + 1)), "#dcdcaa"))
        lines.append((f"  year = 2026   while year == 2026: ...", "#808080"))
    elif 28.0 <= t < 32.6:
        k = int((t - 28.0) * 9)
        lines.append(("  " + "  ".join(["T-00"] * min(9, k + 1)) + "  ...", "#f48771"))
        if t < 31.4:
            lines.append((f"  still 2026  |  loop iterations: {1 + int((t - 28) * 48210):,}", "#f48771"))
        else:
            lines.append(("  still 2026... the 6 breaks its loop  ->  2027", "#89d185"))
    if t >= 42.0:
        run = "python live/new_year_2027.py"
        lines = [(ps + run[:int((t - 42.0) * 60)], "#cccccc")]
        if t > 42.65:
            lines.append(("T-10  T-09  T-08  T-07  T-06  T-05  T-04  T-03  T-02  T-01  T-00", "#dcdcaa"))
            lines.append(("still 2026... the 6 breaks its loop", "#89d185"))
            lines.append(("happy new year 2027  |  saved happy_new_year_2027.png", "#f9a8d4"))
    y = PANY + 40
    for (txt, col) in lines:
        d.text((SB + 14, y), txt, font=termf, fill=col, anchor="lm"); y += 19
    return np.asarray(im).astype(np.float32) / 255
