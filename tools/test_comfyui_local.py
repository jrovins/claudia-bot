"""B.1 module-level test: drive comfyui.submit/poll_wait/download_output end-to-end
against a live ComfyUI, using a synthetic clip dict (no full slop project needed).

Run:  ~/.claudia/venv/bin/python tools/test_comfyui_local.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slop.gen import comfyui

# synthetic clip: start plate + song window (the smoke-test inputs)
in_dir = comfyui.input_dir()
clip = {
    "id": "test_local",
    "kind": "sung",
    "start": str(in_dir / "claudia_ref.png"),
    "body": {"prompt": "A young woman sings to the camera, close-up, studio light",
             "duration": 5},
    "window": {"wav": str(in_dir / "song_window.wav")},
    "seed": 7,
}
pdir = Path("/tmp")          # _stage only needs absp() to resolve the start/window

# submit() manages the lifecycle itself: teardown -> handoff (stop Ollama + wait
# for free GPUs) -> fresh ComfyUI -> render -> teardown.
t0 = time.time()
prompt_id, wf = comfyui.submit(pdir, clip)
print("submitted", prompt_id, "frames", wf["8"]["inputs"]["length"])

entry = comfyui.poll_wait(prompt_id, wait_s=3600)
status = entry.get("status") or {}
if entry.get("_error"):
    print("ERROR:", entry["_error"]); sys.exit(1)
assert status.get("completed"), f"not completed: {status}"
print(f"rendered in {time.time()-t0:.0f}s")

out = Path("/tmp/test_local_take.mp4")
comfyui.download_output(entry, out)
print("downloaded", out, out.stat().st_size, "bytes")
print("PASS")
