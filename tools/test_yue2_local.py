"""B.3 module-level test: drive yue2.generate end-to-end (a 30 s original song).
The provider manages the full GPU lifecycle (teardown -> handoff -> fresh ComfyUI ->
render -> teardown). Run from a terminal / in the background, NOT inline in the
orchestrator session (a model request mid-render would reload the orchestrator onto
the A4000s and OOM the render).

Run:  ~/.claudia/venv/bin/python tools/test_yue2_local.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slop.gen import yue2

pdir = Path("/tmp/yue2_test_project"); pdir.mkdir(parents=True, exist_ok=True)

style = "English, soulful jazz-pop, expressive female vocal, relaxed 88 BPM, Rhodes piano, upright bass, brushed drums, warm and intimate"
lyrics = """[Verse]
Streetlights shimmer on the pavement
Midnight breathing soft and slow

[Chorus]
Stay with me until the morning
Let the city fade away
"""

t0 = time.time()
r = yue2.generate(pdir, style=style, lyrics=lyrics, seconds=30, seed=42, yes=True, as_song=True)
print("rendered in", round(time.time() - t0), "s")
print("flac:", r["flac"])
if r.get("song"):
    print("master:", r["song"])
import subprocess
for f in [r["flac"], r.get("song")]:
    if f:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-show_entries", "stream=codec_type,codec_name,sample_rate,channels",
                            "-of", "default=noprint_wrappers=1", f], capture_output=True, text=True)
        print(f, "->", p.stdout.strip().replace("\n", " | "))
print("PASS")
