"""B.4b module-level test: Qwen reference images (identity anchors). Drives
stills.generate end-to-end with refs (one render), then checks the FLUX-ref
refusal and the 16-ref cap (no GPU for those two). Run from a terminal / in the
background, NOT inline in the orchestrator session (a model request mid-render
would reload the orchestrator onto the A4000s and OOM the render).

Run:  ~/.claudia/venv/bin/python tools/test_stills_refs.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slop.gen import stills
from slop.config import SlopError

pdir = Path("/tmp/stills_refs_test"); pdir.mkdir(parents=True, exist_ok=True)
prompt = ("A cinematic close-up of a young woman singing to the camera, studio light, "
          "warm tones, shallow depth of field, photorealistic")

# a reference image (a generated plate would be the real case; a solid PNG stands in)
ref = pdir / "ref.png"
if not ref.is_file():
    from PIL import Image
    Image.new("RGB", (768, 432), (120, 80, 60)).save(ref)

# 1. Qwen with one ref: full render
t0 = time.time()
out = pdir / "test_qwen_ref.png"
r = stills.generate(pdir, model="qwen", prompt=prompt, width=1344, height=768, seed=42,
                    out=out, refs=[ref], yes=True)
import subprocess
p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height",
                    "-of", "default=noprint_wrappers=1", out], capture_output=True, text=True)
side = (pdir / "test_qwen_ref.json").read_text()
assert "refs" in side, "sidecar should record the refs"
print(f"qwen+ref: rendered in {time.time()-t0:.0f}s -> {out} ({p.stdout.strip().replace(chr(10), ' | ')})")

# 2. FLUX with a ref: refused (no GPU)
try:
    stills.build_workflow("flux", prompt, refs=["x.png"])
    raise SystemExit("FAIL: FLUX accepted refs")
except SlopError as e:
    print(f"flux+ref refused: {e}")

# 3. Qwen with 17 refs: refused (no GPU)
try:
    stills.build_workflow("qwen", prompt, refs=[f"x{i}.png" for i in range(17)])
    raise SystemExit("FAIL: 17 refs accepted")
except SlopError as e:
    print(f"17 refs refused: {e}")

# 4. Qwen with 16 refs: accepted (workflow shape check, no GPU)
wf = stills.build_workflow("qwen", prompt, refs=[f"x{i}.png" for i in range(16)])
enc = wf["4"]["inputs"]
assert enc["image"] == ["20", 0] and enc["image_15"] == ["35", 0]
assert all(wf[str(20 + i)]["class_type"] == "LoadImage" for i in range(16))
print("16 refs: workflow wired (LoadImage nodes 20-35 into encoder images)")
print("PASS")
