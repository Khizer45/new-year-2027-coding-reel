"""render.py - render the full reel (scene on top + VS Code typing at the bottom) with its music.

Steps it runs for you:
  1. code/film.py renders the 1530 frames in N parts at the same time (one per CPU core)
  2. ffmpeg joins the parts into one silent video
  3. build/audio.py makes the music and sound (numpy only, nothing is downloaded)
  4. ffmpeg puts the music on the video  ->  out/new-year-2027-reel.mp4

Needs: Python 3.10+, ffmpeg on PATH, pip install -r requirements.txt
Run:   python render.py               (4 parts)
       python render.py --parts 8     (more parts if you have more cores)
       python render.py --still 30 49 (only save a few frames as png, quick check)
"""
import argparse, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "out")
FPS, DUR = 30, 51.0
NF = int(FPS * DUR)

ap = argparse.ArgumentParser()
ap.add_argument("--parts", type=int, default=4)
ap.add_argument("--still", type=float, nargs="*", help="save these seconds as png frames and stop")
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
film = os.path.join(ROOT, "code", "film.py")

if args.still:
    subprocess.run([sys.executable, film, "still", *map(str, args.still)], cwd=OUT, check=True)
    print("saved in", OUT)
    sys.exit()

t0 = time.time()
step = -(-NF // args.parts)
jobs, parts = [], []
for k in range(args.parts):
    a, b = k * step, min(NF, (k + 1) * step)
    if a >= b:
        break
    part = os.path.join(OUT, f"part{k}.mp4")
    parts.append(part)
    jobs.append(subprocess.Popen([sys.executable, film, str(a), str(b), part], cwd=OUT))
    print(f"part {k}: frames {a}-{b - 1}")

wav = os.path.join(OUT, "mix.wav")
print("making the music ...")
subprocess.run([sys.executable, os.path.join(ROOT, "build", "audio.py"), wav], check=True)

for j in jobs:
    if j.wait() != 0:
        sys.exit("a part failed, see the error above")

lst = os.path.join(OUT, "parts.txt")
with open(lst, "w") as f:
    f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
video = os.path.join(OUT, "video.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", video],
               cwd=OUT, check=True)
reel = os.path.join(OUT, "new-year-2027-reel.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", reel], check=True)
for p in parts + [lst, video]:
    os.remove(p)
print(f"done in {time.time() - t0:.0f} s  ->  {reel}")
