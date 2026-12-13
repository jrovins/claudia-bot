"""B.4 module-level test: drive stills.generate end-to-end for both local models
(flux, then qwen). The provider manages the full GPU lifecycle (teardown -> handoff ->
fresh ComfyUI -> render -> download -> teardown). Run from a terminal / in the
background, NOT inline in the orchestrator session (a model request mid-render would
reload the orchestrator onto the A4000s and OOM the render).

Run:  ~/.claudia/venv/bin/python tools/test_stills_local.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slop.gen import stills

pdir = Path("/tmp/stills_test_project"); pdir.mkdir(parents=True, exist_ok=True)
prompt = ("A cinematic close-up of a young woman singing to the camera, studio light, "
          "warm tones, shallow depth of field, photorealistic")

for model in ("flux", "qwen"):
    t0 = time.time()
    out = pdir / f"test_{model}.png"
    r = stills.generate(pdir, model=model, prompt=prompt, width=1344, height=768, seed=42,
                        out=out, yes=True)
    import subprocess
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height",
                        "-of", "default=noprint_wrappers=1", out], capture_output=True, text=True)
    print(f"{model}: rendered in {time.time()-t0:.0f}s -> {out} ({p.stdout.strip().replace(chr(10), ' | ')})")
print("PASS")
