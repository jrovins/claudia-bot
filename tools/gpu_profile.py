"""B.5 GPU profile: render one job per local model and measure time + peak VRAM per
A4000. One process: the render runs in the main thread, a sampler thread polls
nvidia-smi every 5 s and records peak memory per 16 GB card. Results append to
/tmp/gpu_profile.csv and print a summary line.

Run (from a terminal / background — NOT inline in the orchestrator session):
  ~/.claudia/venv/bin/python tools/gpu_profile.py h3
  ~/.claudia/venv/bin/python tools/gpu_profile.py yue2 --seconds 60
  ~/.claudia/venv/bin/python tools/gpu_profile.py stills --model flux
  ~/.claudia/venv/bin/python tools/gpu_profile.py stills --model qwen
"""
import sys, time, csv, threading, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slop.gen import comfyui, yue2, stills

stop = threading.Event()
peaks = {}
lock = threading.Lock()

def sample():
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit() and int(parts[2]) >= 16000:
                    idx, used = parts[0], int(parts[1])
                    with lock:
                        peaks[idx] = max(peaks.get(idx, 0), used)
        except Exception:
            pass
        stop.wait(5)

def run(mode, **kw):
    t = threading.Thread(target=sample, daemon=True)
    t0 = time.time()
    t.start()
    try:
        if mode == "h3":
            # H3 needs BOTH A4000s free for the whole render. Launch it with bash()
            # and END THE TURN immediately — any LLM turn during the render reloads
            # the orchestrator model onto the A4000s and OOMs it.
            in_dir = comfyui.input_dir()
            clip = {"id": "profile_h3", "kind": "sung",
                    "start": str(in_dir / "claudia_ref.png"),
                    "body": {"prompt": "A young woman sings to the camera, close-up, studio light",
                             "duration": 5},
                    "window": {"wav": str(in_dir / "song_window.wav")}, "seed": 7}
            pid, wf = comfyui.submit(Path("/tmp"), clip)
            entry = comfyui.poll_wait(pid, wait_s=3600)
            assert not entry.get("_error"), entry.get("_error")
            assert (entry.get("status") or {}).get("completed")
            comfyui.download_output(entry, Path("/tmp/profile_h3_take.mp4"))
        elif mode == "yue2":
            pdir = Path("/tmp/profile_yue2"); pdir.mkdir(exist_ok=True)
            yue2.generate(pdir, style="acoustic folk, warm female voice, gentle guitar",
                          lyrics="La la la, the morning light is breaking",
                          seconds=kw["seconds"], seed=42, yes=True)
        elif mode == "stills":
            pdir = Path("/tmp/profile_stills"); pdir.mkdir(exist_ok=True)
            r = stills.generate(pdir, model=kw["model"],
                               prompt="A cinematic close-up of a young woman singing to the camera, studio light, warm tones",
                               width=1344, height=768, seed=42,
                               out=pdir / f"profile_{kw['model']}.png", yes=True)
    finally:
        stop.set()
        comfyui.teardown()
    dt = time.time() - t0
    with lock:
        p1, p2 = peaks.get("1", 0), peaks.get("2", 0)
    row = {"mode": mode, "seconds": kw.get("seconds", 5), "model": kw.get("model", ""),
           "wall_s": int(dt), "peak_gpu1_mib": p1, "peak_gpu2_mib": p2,
           "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    new = not Path("/tmp/gpu_profile.csv").exists()
    with open("/tmp/gpu_profile.csv", "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new: w.writeheader()
        w.writerow(row)
    print(f"PROFILE {mode}: wall {dt:.0f}s, peak GPU1 {p1} MiB, GPU2 {p2} MiB", flush=True)
    print("PASS", flush=True)

if __name__ == "__main__":
    args = sys.argv[1:]
    mode = args[0]
    kw = {}
    if "--seconds" in args: kw["seconds"] = int(args[args.index("--seconds")+1])
    if "--model" in args: kw["model"] = args[args.index("--model")+1]
    run(mode, **kw)
