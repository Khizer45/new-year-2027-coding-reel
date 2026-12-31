# Happy New Year 2027 — a coding reel made with Python

![cover](new-year-2027-cover.png)

A vertical 9:16 animation (1080×1920, 30 fps, 51 s) made only with code: thousands of glowing particles,
real VS Code typing, and music that is also made in code. **No video editor, no stock footage, no downloaded music.**

**The story:** a pair of neon glasses gathers out of a swirl of particles with **2026** in the lenses. A city pours out
of the lenses and builds itself out of light around a tall tower. The countdown runs 10 … 00, and then… nothing.
The year is stuck at 2026. The **6** cracks open, unwinds into a **7**, fireworks fill the sky, four jets write
**2027** in smoke, curtains open and **HAPPY NEW YEAR** forms over the city.

> The finished video is **not** in this repo (it is about 90 MB). Run the code below to make it yourself.

---

## The twist, explained

The countdown runs inside a loop:

```python
while year == 2026:
    ...
```

Zero arrives, but nothing inside the loop changes the year, so the loop never ends (an infinite loop).
The terminal keeps printing `T-00 T-00 T-00` and counts the loop iterations (past 150,000).
The fix is typed live, while it is stuck:

```python
def break_the_loop(y):
    """a 6 is a 7 that hasn't opened up yet"""
```

A **6** is a closed loop. Open the loop and straighten it, and you get a **7**.
So 2026 only became 2027 when the 6 broke its loop. *New year message: break your loops.*
The last line on screen is `while True: celebrate()` — a loop you do want to keep running.

---

## Files

| File | What it is |
|---|---|
| `code/happy_new_year_2027.py` | **Start here.** One file: the whole animation in a window, saved as an mp4 **with music and sound** |
| `code/live/new_year_2027.py` | The file that is typed live in the reel. Runs on its own: prints the countdown and the stuck loop, saves a PNG |
| `code/film.py` | Renders the full reel: the scene on top, VS Code at the bottom, curtains, fullscreen ending |
| `code/vscode_pane.py` | Draws the VS Code window (explorer, tabs, autocomplete, minimap, terminal, status bar) and the live typing |
| `build/audio.py` | The music and every sound, made with numpy |
| `build/typing_times.json` | When each key is pressed in the reel (for the keyboard clicks) |
| `build/shells.json` | When each firework launches and bursts (for the booms and whistles) |
| `render.py` | Renders the full reel in 4 parts at once, joins them and adds the music |
| `fonts/` | Put the fonts here (see [Fonts](#fonts)) |
| `notes.txt` | Timeline, hooks, hidden details, caption and hashtags |
| `design/brief.txt` | The design brief: layout, timeline, hidden details, audio |

---

## Quick start (Windows + VS Code)

1. Install **Python 3.10 or newer** from python.org (tick *"Add Python to PATH"*).
2. Open this folder in VS Code, then open a terminal (**Terminal → New Terminal**).
3. Install the packages:

   ```bash
   pip install numpy pillow opencv-python
   ```

4. Run the one-file animation:

   ```bash
   cd code
   python happy_new_year_2027.py
   ```

   A window opens and shows the frames as they are made. When it is done it saves
   `happy_new_year_2027.mp4` and then plays it in a loop **with sound**. Press **q** or **Esc** to close.

Useful options:

```bash
python happy_new_year_2027.py --scale 1          # full 1080x1920 (slower)
python happy_new_year_2027.py --fps 15           # half the frames, twice as fast
python happy_new_year_2027.py --start 28 --end 34   # only the twist
python happy_new_year_2027.py --still 49.5       # save one frame as a png
python happy_new_year_2027.py --no-window        # no window, only the file
python happy_new_year_2027.py --no-sound         # picture only
```

The default size (540×960) takes a few minutes on a normal laptop.

### Getting the sound inside the mp4 (ffmpeg)

The music is always made and saved as `happy_new_year_2027.wav`. To get **one mp4 with picture and sound**,
the script needs **ffmpeg**:

- **Windows:** open PowerShell and run `winget install Gyan.FFmpeg`, then close and reopen VS Code.
  (Or download it from ffmpeg.org, unzip it and add its `bin` folder to PATH.)
- **macOS:** `brew install ffmpeg`
- **Linux:** `sudo apt install ffmpeg`

Check it with `ffmpeg -version`. Without ffmpeg you get `happy_new_year_2027_silent.mp4` plus the `.wav`,
and you can join them in any video editor (CapCut, etc).

**Does sound play live?** While the frames are being made, the window is silent, because making frames is slower than
real time. When it is done, the finished video loops in the window **with sound** (Windows uses the built-in `winsound`;
macOS `afplay`; Linux `paplay`/`aplay`). No extra library is needed.

### Run the live file

```bash
cd code/live
python new_year_2027.py
```

It prints the countdown, gets stuck in the loop, breaks it, and saves `happy_new_year_2027.png`.

---

## Render the full reel (with VS Code at the bottom)

This is the exact version that was posted: scene on top, VS Code typing at the bottom, curtains and a fullscreen ending.

```bash
pip install -r requirements.txt
python render.py
```

It saves `out/new-year-2027-reel.mp4`. About 4 minutes on a 4-core CPU. `render.py` does these steps for you:

```bash
# 1. render the 1530 frames in 4 parts at once
python code/film.py 0 383 part0.mp4
python code/film.py 383 766 part1.mp4
python code/film.py 766 1149 part2.mp4
python code/film.py 1149 1530 part3.mp4
# 2. join the parts (parts.txt lists: file 'part0.mp4' ... file 'part3.mp4')
ffmpeg -f concat -safe 0 -i parts.txt -c copy video.mp4
# 3. make the music
python build/audio.py mix.wav
# 4. put the music on the video
ffmpeg -i video.mp4 -i mix.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -shortest new-year-2027-reel.mp4
```

Quick check of a few frames without rendering everything: `python render.py --still 2 30 49`

### Fonts

The full reel uses free fonts. Put them in the `fonts/` folder with these names
(details in [`fonts/README.txt`](fonts/README.txt)):

| Name in `fonts/` | Font | Where |
|---|---|---|
| `jbm.ttf` | JetBrains Mono (variable file) | fonts.google.com |
| `mont800.ttf` | Montserrat ExtraBold | fonts.google.com |
| `mont600.ttf` | Montserrat SemiBold | fonts.google.com |
| `inter-regular.ttf` | Inter Regular | fonts.google.com |
| `inter-semibold.ttf` | Inter SemiBold | fonts.google.com |
| `codicon.ttf` | VS Code icons | github.com/microsoft/vscode-codicons (Releases) |

Without them the reel still renders, but with a plain system font, and the VS Code icons show as boxes.
To keep the fonts somewhere else, set `NY_FONTS` to that folder (`set NY_FONTS=C:\my\fonts` on Windows).
The one-file animation does not need these fonts.

---

## How the music is made

Every sound is made with numpy: sine waves, filtered noise and simple envelopes, written to a wav file.
Nothing is downloaded, so there is no copyright problem with the audio.

- **0–28 s:** a quiet, mysterious pad, music-box sparkles while the glasses and the city build, a tick and a deep pulse
  on every second of the countdown, and a riser into zero.
- **28–31 s:** the expected hit never comes. Silence, a digital stutter (the stuck loop) and a low drone.
- **31.4 s:** a glass crack as the 6 breaks its loop, then the **drop** at 32.7 s:
  - a **shehnai-style** melody in raag Kafi: harmonics shaped like a double-reed instrument, a nasal tone, vibrato and
    slides between notes (meend)
  - **dhol** (low and high drum hits on a bhangra-style beat) and a **tanpura** drone
  - **fireworks:** a whistle on the way up, a boom on each burst (timed from `shells.json`), crackle after
  - **anar** fountains hissing, four **jets** flying past, the **curtains**, and a **crowd** cheering and clapping
- The reel version also adds **keyboard clicks** for every typed character (from `typing_times.json`).

In the one-file animation the same music is made inside `happy_new_year_2027.py` (the `make_audio` function),
without the keyboard clicks.

---

## License

[MIT](LICENSE) © 2026 Khizer Hayat. Use it, change it, make your own reels with it.
A credit or a tag is appreciated.
