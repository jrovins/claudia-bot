"""Local provider: H3 Ref2VA video through the local ComfyUI HTTP API (submit-then-poll, like OpenRouter but free).

The clip's start plate is the reference image, the song window is the reference audio; H3 sings to it and
generates its own soundtrack (verified in the 2026-12-12 smoke test) — so `slop clip sync` (avsync) decides
how much of the take stays in the cut. No tunnel, no hosting, no money: the only cost is time on the render
GPUs (any combination of cards — see check_capacity), and one H3 render runs at a time (one ComfyUI process).

Env:
  SLOP_COMFYUI_URL          base URL (default http://127.0.0.1:8188)
  SLOP_COMFYUI_INPUT_DIR    ComfyUI input dir (default ~/ComfyUI/input)
  SLOP_OLLAMA_HANDOFF_MODEL model to `ollama stop` before a render (default qwen3.8-mtp-draft3; "" disables)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile

from ..config import SlopError, load_project
from ..gpu import config as gpc
from . import store, templates as tpl

FPS = 24
H3_MIN_FRAMES = 124            # trained minimum; shorter clips pad to this and the cut happens at the edit
H3_MAX_FRAMES = 362
MODEL = "h3-ref2va"
UNET = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
CLIP_NAME = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
SAVE_NODE = "15"               # SaveVideo node id in the workflow below


def base_url() -> str:
    return os.environ.get("SLOP_COMFYUI_URL", "http://127.0.0.1:8188")


def input_dir() -> Path:
    return Path(os.environ.get("SLOP_COMFYUI_INPUT_DIR", str(Path.home() / "ComfyUI" / "input")))


# Measured peak VRAM (GiB) per job, TOTAL across the render GPUs (B.5 profile, 2026-12-13,
# 2x 16 GB). ComfyUI/PyTorch span every visible card, so the gate is on TOTAL VRAM,
# not card count or size: 2x16, 2x24, 24+16, 24+8, or a single 32 GB card all pass H3/FLUX
# (28.7/28.8 GiB); a single 24 GB card does not. The gate is informational on this machine
# (the measured numbers) and a hard preflight on others (fail before the hand-off, not
# mid-render).
REQUIREMENTS_GIB = {
    "h3": 28.7,        # clips: 15.5 + 13.3 across the render GPUs (750 s cold)
    "flux": 28.8,      # stills: 12.3 GB UNET + 4.8 GB T5-XXL fp8 (447 s cold)
    "qwen": 15.5,      # stills: 6.8 GB UNET + 8.8 GB encoder (85 s)
    "yue2": 4.5,       # song: autoregressive plan + codec sampling, flat 45-90 s
}


def check_capacity(job: str) -> None:
    """Refuse a local render whose measured VRAM requirement exceeds the total VRAM of
    the render GPUs — BEFORE the hand-off, so an under-provisioned machine fails fast
    instead of mid-render. `job` is one of REQUIREMENTS_GIB (h3, flux, qwen, yue2)."""
    req = REQUIREMENTS_GIB[job]
    total_gib = gpc.total_vram_mib() / 1024
    if total_gib < req:
        names = ", ".join(g["name"] for g in gpc.render_gpus()) or "(none detected)"
        raise ProviderError(f"{job} needs ~{req:g} GiB total VRAM, but the render GPUs have "
                            f"~{total_gib:g} GiB ({names}). H3 and FLUX span every visible card, "
                            f"so add VRAM (or pick qwen/yue2, which fit one 16 GB card).")


def gpu_env() -> dict:
    """The CUDA_VISIBLE_DEVICES env for a fresh ComfyUI process, restricted to the render
    GPUs (nvidia-smi indices, comma-joined). Empty dict = no restriction (all cards
    visible — correct when the render GPUs are every card, the common case). Keeps a
    machine with extra cards (a Quadro, a display card) from leaking VRAM to a render."""
    try:
        allg = gpc._all_gpus()
    except Exception:
        return {}
    if not allg:
        return {}
    want = {g["index"] for g in gpc.render_gpus()}
    if want == {g["index"] for g in allg}:
        return {}
    return {"CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in sorted(want))}


def _http(method: str, path: str, data: dict | None = None, timeout: int = 60) -> bytes:
    url = base_url() + path
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method,
                                 headers={"Content-Type": "application/json"} if body else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise ProviderError(f"ComfyUI {method} {path} -> HTTP {e.code}: {e.read()[:400]!r}") from e
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise ProviderError(f"ComfyUI {method} {path} unreachable: {e}") from e


class ProviderError(Exception):
    """A provider failure. `status` is "failed" for a definite failure, "unknown_outcome"
    when a request may have been billed (never re-sent blindly)."""
    def __init__(self, msg: str, status: str = "failed"):
        super().__init__(msg)
        self.status = status


def reachable() -> bool:
    try:
        _http("GET", "/system_stats", timeout=5)
        return True
    except ProviderError:
        return False


def weight_cache_warm() -> bool:
    """True when a ComfyUI process already holds the H3 weight cache (a render in this process
    skips the ~150 s cold fill)."""
    try:
        data = json.loads(_http("GET", "/object_info/H3MultiStream", timeout=5))
        return bool(data)          # node present; true warmth is only known in-process, this is the cheap proxy
    except ProviderError:
        return False


# Render-GPU selection: single source of truth in slop/gpu/config.py
# (SLOP_GPU_UUIDS / SLOP_GPU_INDICES env, else auto-detect cards >= 16 GB; UUID-keyed,
# stable across index changes). Design: research/gpu_config_single_source.md.
# The Ollama router's CUDA_VISIBLE_DEVICES stays machine config; the router check is
# index-agnostic (_check_ollama_router).


def _loaded_models() -> list[str]:
    """Names of the models currently loaded in Ollama (from `ollama ps`)."""
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    names = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if parts and parts[0] and not parts[0].startswith("NAME"):
            names.append(parts[0])
    return names


def _gpu_busy() -> bool:
    """True while any render GPU still has more than the free threshold in use."""
    cfg = gpc.load()
    gpus = gpc.render_gpus(cfg)
    if not gpus:
        return True
    return any(g["used_mib"] > cfg.free_mib for g in gpus)


COMFYUI_PROC = "venv/bin/python main.py --listen 127.0.0.1 --port 8188"
COMFYUI_DIR = os.environ.get("SLOP_COMFYUI_DIR", os.path.expanduser("~/ComfyUI"))


def _foreign_gpu_apps() -> list[str]:
    """Compute apps OTHER than Ollama's llama-server on the render GPUs (i.e. ComfyUI or
    anything else holding their VRAM)."""
    try:
        cfg = gpc.load()
        idx = {g["uuid"]: g["index"] for g in gpc.render_gpus(cfg)}
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name,used_memory",
                               "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout
        out = []
        for line in apps.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[1] in idx and "llama-server" not in parts[2]:
                out.append(f"pid {parts[0]} {parts[2]} (GPU {idx[parts[1]]})")
        return out
    except (OSError, subprocess.TimeoutExpired):
        return ["(nvidia-smi unavailable)"]


def teardown(timeout_s: float = 300.0) -> None:
    """Kill the ComfyUI process and wait until ITS allocations are gone (no non-Ollama
    compute apps on the render GPUs). A ComfyUI that just finished a render keeps the H3 model
    on the GPUs; if the orchestrator model loads on top of that, it splits onto CPU and
    runs slow (the post-render degradation). ComfyUI is a per-render process for this
    reason. Only ComfyUI's VRAM is waited on here — the Ollama model is handoff()'s job,
    and it is expected to be loaded while the orchestrator session is active."""
    try:
        subprocess.run(["pkill", "-f", COMFYUI_PROC], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        pass
    t0 = time.time()
    while _foreign_gpu_apps():
        if time.time() - t0 > timeout_s:
            raise ProviderError(f"ComfyUI VRAM was not released within {timeout_s:.0f}s: {_foreign_gpu_apps()}")
        time.sleep(5)


def ensure_running(timeout_s: float = 300.0) -> None:
    """Start a fresh ComfyUI if none is up (a fresh process per render avoids stale GPU
    allocations from a previously failed render)."""
    if reachable():
        return
    log = open("/tmp/comfyui.log", "a")
    # start_new_session: ComfyUI must outlive the caller. `clip submit` is one-shot
    # (submit, then exit) but the render runs ~13 min — as a child in the caller's
    # process group it gets reaped when the caller exits and the render dies. Its own
    # session keeps it alive; teardown() finds it by pattern (pkill -f), not by group.
    # env: CUDA_VISIBLE_DEVICES restricted to the render GPUs (no-op when they are
    # every card) so extra cards never leak VRAM into the render.
    env = dict(os.environ)
    env.update(gpu_env())
    subprocess.Popen([os.path.join(COMFYUI_DIR, "venv/bin/python"), "main.py",
                      "--listen", "127.0.0.1", "--port", "8188"],
                     cwd=COMFYUI_DIR, stdout=log, stderr=log, start_new_session=True, env=env)
    t0 = time.time()
    while not reachable():
        if time.time() - t0 > timeout_s:
            raise ProviderError(f"ComfyUI did not come up at {base_url()} within {timeout_s:.0f}s")
        time.sleep(5)


def _check_ollama_router() -> None:
    """The respawning router must be the systemd one (it carries CUDA_VISIBLE_DEVICES,
    pinning the model to the render GPUs; a manually-started router has no env and can park
    part of the model on a non-render card, which then never frees for the render). Check
    the router's parent (systemd = pid 1); if the env is readable, also require
    CUDA_VISIBLE_DEVICES to be set (any value — the exact indices are machine-specific).
    The provider cannot restart the service itself (no sudo) — it refuses with the exact
    fix."""
    try:
        out = subprocess.run(["pgrep", "-f", "ollama serve"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired):
        return
    pids = out.split()
    if not pids:
        return
    pid = pids[0]
    try:
        with open(f"/proc/{pid}/stat") as fh:
            ppid = fh.read().split(") ")[1].split()[1]
        if ppid != "1":
            raise ProviderError(f"the Ollama router (pid {pid}) is not under systemd (ppid {ppid}): a manually-started "
                                "router has no CUDA_VISIBLE_DEVICES and can load the model onto a non-render card. "
                                "Fix: sudo systemctl restart ollama, then re-run the render")
    except OSError:
        return
    try:
        with open(f"/proc/{pid}/environ", "rb") as fh:
            env = fh.read().decode("utf-8", "replace")
    except OSError:
        return                                    # env not readable without sudo: the ppid check is the proxy
    if "CUDA_VISIBLE_DEVICES=" not in env:
        raise ProviderError(f"the Ollama router (pid {pid}) has no CUDA_VISIBLE_DEVICES in its env: it can load the "
                            "model onto a non-render card. Fix: sudo systemctl restart ollama, then re-run the render")


def _ollama_service_active() -> bool:
    """True while the Ollama service (router + llama-server) is running."""
    try:
        out = subprocess.run(["pgrep", "-f", "ollama serve"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(out.split())


def _stop_ollama_service() -> bool:
    """Stop the whole Ollama service (systemctl). True on success. The service, not just the
    model, must go: an active router reloads the model onto the render GPUs on the next request,
    which is what corrupts the hand-off (the orchestrator runs on Ollama)."""
    try:
        r = subprocess.run(["sudo", "systemctl", "stop", "ollama"], capture_output=True, text=True, timeout=60)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _start_ollama_service() -> bool:
    """Restart the Ollama service (systemctl). True on success."""
    try:
        r = subprocess.run(["sudo", "systemctl", "start", "ollama"], capture_output=True, text=True, timeout=60)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def handoff(timeout_s: float = 1200.0) -> None:
    """Free the render GPUs: stop the Ollama SERVICE, then WAIT until the cards are actually
    free. Stopping the service (not just `ollama stop <model>`) is what makes the hand-off
    clean: the orchestrator runs on Ollama, so a live router reloads the model onto the
    render GPUs on the next request and splits it onto CPU (the 4%/96% offload). A service that
    is already down (stopped by the batch, or by the orchestrator's bash wrapper before it
    ended its turn) is skipped — the brief connection errors at the end of the hand-off are
    expected and recoverable. Fallback: no systemd/sudo -> `ollama stop <model>`
    (SLOP_OLLAMA_HANDOFF_MODEL picks the model; default: every loaded model)."""
    if _ollama_service_active():
        print("\033[31mHANDOFF IN PROGRESS: the orchestrator LLM is being moved off the GPUs "
              "for this render. Do not send any more prompts until the LLM resumes control."
              " (the brief connection errors at the end of the handoff are expected and recoverable.)\033[0m",
              file=sys.stderr, flush=True)
        if not _stop_ollama_service():
            # no systemd/sudo: fall back to unloading the model(s)
            model = os.environ.get("SLOP_OLLAMA_HANDOFF_MODEL", "")
            names = [model] if model else _loaded_models()
            for name in names:
                try:
                    subprocess.run(["ollama", "stop", name], capture_output=True, timeout=60)
                except (OSError, subprocess.TimeoutExpired) as e:
                    raise ProviderError(f"could not stop {name} (the render GPUs must be free for H3): {e}") from e
            # `ollama stop` returns before the runner actually releases VRAM; give it a beat.
            if names:
                time.sleep(5)
    _check_ollama_router()
    t0 = time.time()
    while _gpu_busy():
        if time.time() - t0 > timeout_s:
            raise ProviderError(f"the render GPUs did not free up within {timeout_s:.0f}s "
                                f"(is another session still using the Ollama model?)")
        time.sleep(10)


def restore() -> None:
    """Restart the Ollama service after a local render (the pair of handoff()). Idempotent:
    a no-op when the service is already up (a redundant `systemctl start` is harmless), so
    it is safe to call from a different process than the one that ran handoff() — which is
    exactly the standalone clip case (submit stops the service, the later poll restarts it).
    The render flow calls this on both the success and the failure path; the batch opts out
    (restore_ollama=False) to keep the service down between clips. The orchestrator never
    comes back to a stopped Ollama."""
    if _ollama_service_active():
        return
    _start_ollama_service()


def _stage(pdir: Path, c: dict) -> tuple[str, str]:
    """Copy the start plate and the song window into ComfyUI's input dir; return their input names."""
    in_dir = input_dir()
    in_dir.mkdir(parents=True, exist_ok=True)
    start = store.absp(pdir, c.get("start"))
    if not (start and Path(start).is_file()):
        raise ProviderError(f"{c['id']} has no start plate on disk ({c.get('start')})")
    window = (c.get("window") or {}).get("wav") or (c.get("window") or {}).get("file")
    window = store.absp(pdir, window)
    if not (window and Path(window).is_file()):
        raise ProviderError(f"{c['id']} has no song window file ({window})")
    img = in_dir / f"claudia_{c['id']}_start{Path(start).suffix}"
    aud = in_dir / f"claudia_{c['id']}_window.wav"
    shutil.copyfile(start, img)
    if c.get("silent_audio"):
        # Motion clip: the master plays the real song, so the clip's own soundtrack is
        # discarded. Feeding H3 the song makes it perform (mouth movement); silence gives
        # it nothing to perform to.
        dur = float((c.get("window") or {}).get("t1", 0)) - float((c.get("window") or {}).get("t0", 0))
        sr = 44100
        data = np.zeros(int(dur * sr), dtype=np.float32)
        soundfile.write(str(aud), data, sr)
    else:
        shutil.copyfile(window, aud)
    return img.name, aud.name



def h3_prompt_tags(prompt: str) -> str:
    """OpenRouter-style reference tags -> H3's native <Picture i> / <Audio j> syntax.
    Local H3 only: the H3 tokenizer emits <Picture i> / <Audio j> labels for its
    references (comfy_extras/nodes_minimax_h3.py); @ImageN / @AudioN are meaningless
    tokens to it. @ImageN and @VideoN are mapped to the picture ordinals in order of
    first appearance; @AudioN maps to <Audio N> (standalone audio references are
    numbered 1-based in request order, which is what we submit)."""
    pic = {}
    def _img(m):
        n = int(m.group(1))
        if n not in pic:
            pic[n] = len(pic) + 1
        return f"<Picture {pic[n]}>"
    prompt = re.sub(r"@Image(\d+)", _img, prompt)
    def _vid(m):
        n = int(m.group(1))
        if n not in pic:
            pic[n] = len(pic) + 1
        return f"<Picture {pic[n]}>"
    prompt = re.sub(r"@Video(\d+)", _vid, prompt)
    return re.sub(r"@Audio(\d+)", r"<Audio \1>", prompt)


def _expand_lead(pdir, prompt: str) -> str:
    """Expand {lead}/{far}/{her}/{possessive}/{pronoun} placeholders from project.json lead."""
    try:
        lw = tpl.lead_words(load_project(pdir))
    except Exception:
        return prompt
    far = lw["far"] or lw["canon"]
    for ph, val in (("{lead}", lw["canon"]), ("{her}", lw["canon"]),
                    ("{far}", far), ("{possessive}", lw["possessive"]),
                    ("{lead's}", lw["possessive"]),
                    ("{pronoun}", lw["pronoun"])):
        if ph in prompt and val:
            prompt = prompt.replace(ph, val)
    return prompt


def build_workflow(c: dict, pdir=None, *, ref_image: str, ref_audio: str) -> dict:
    """Map a locked clip onto the H3 Ref2VA graph (the smoke-test topology)."""
    dur = int(c["body"].get("duration") or 5)
    length = max(H3_MIN_FRAMES, min(H3_MAX_FRAMES, dur * FPS))
    silent = bool(c.get("silent_audio"))
    prompt = _expand_lead(pdir, (c["body"].get("prompt") or "").strip()) if pdir else (c["body"].get("prompt") or "").strip()
    prompt = h3_prompt_tags(prompt)
    if "<Picture 1>" not in prompt:
        prompt = prompt + (" The woman matches <Picture 1>." if silent
                           else " The woman matches <Picture 1> and sings to <Audio 1>.")
    _n8 = {"clip": ["2", 0], "prompt": prompt, "width": 1344, "height": 768, "length": length,
           "ref_image_size": "match", "vae": ["3", 0], "ref_images": [["5", 0]]}
    if not silent:
        _n8["audio_vae"] = ["4", 0]
        _n8["ref_audios"] = [["6", 0]]
    wf = {
        "1":  {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "2":  {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP_NAME, "type": "minimax"}},
        "3":  {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "4":  {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "5":  {"class_type": "LoadImage", "inputs": {"image": ref_image}},
        "6":  {"class_type": "LoadAudio", "inputs": {"audio": ref_audio}},
        "7":  {"class_type": "H3MultiStream", "inputs": {
            "model": ["1", 0], "enabled": True, "second_gpu": -1, "exchange": "host",
            "exchange_chunks": 0, "sparse_attention": False, "dynamic_vram": "keep",
            "vram_block_cache": False, "vram_reserve_gb": 2.0, "sparse_vsa": False,
            "weight_cache": True, "cache_ram_reserve_gb": 0.0}},
        "8":  {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": _n8},
        "16": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
    }
    # Anchor guides (chained into the KSampler positive). Two strategies:
    #   motion clips: pin the start plate (identity) at frame 0 AND the midpoint —
    #     test_h3_identity.py: face-NCC 0.63-0.98 vs 0.22-0.30 baseline (2026-12-16).
    #   sung clips: pin the plate at frame 0 ONLY (a closed-mouth plate at the midpoint
    #     would force her mouth shut mid-line), and anchor the REAL SONG audio at frame 0
    #     and the midpoint so H3's soundtrack IS the song and its mouth (locked to that
    #     audio) matches the master. H3 otherwise sings its own performance (NCC ~0.03 vs song).
    if c.get("kind") == "sung":
        wf["17"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
            "positive": ["8", 0], "latent": ["8", 1], "frame_idx": 0,
            "vae": ["3", 0], "audio_vae": None, "image": ["5", 0], "audio": None}}
        wf["18"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
            "positive": ["17", 0], "latent": ["8", 1], "frame_idx": 0,
            "vae": None, "audio_vae": ["4", 0], "image": None, "audio": ["6", 0]}}
        wf["19"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
            "positive": ["18", 0], "latent": ["8", 1], "frame_idx": length // 2,
            "vae": None, "audio_vae": ["4", 0], "image": None, "audio": ["6", 0]}}
        pos = ["19", 0]
    else:
        # Motion clip: pin the start plate (identity) at frame 0. A second pin at the
        # midpoint keeps identity strong but drags the scene back to the start
        # composition — for pure-motion no-face clips (single_anchor=true) that fights
        # the motion, so we pin frame 0 only and let the camera travel.
        wf["17"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
            "positive": ["8", 0], "latent": ["8", 1], "frame_idx": 0,
            "vae": ["3", 0], "audio_vae": None, "image": ["5", 0], "audio": None}}
        if c.get("single_anchor"):
            pos = ["17", 0]
        else:
            wf["18"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
                "positive": ["17", 0], "latent": ["8", 1], "frame_idx": length // 2,
                "vae": ["3", 0], "audio_vae": None, "image": ["5", 0], "audio": None}}
            pos = ["18", 0]
    wf["11"] = {"class_type": "KSampler", "inputs": {
        "model": ["7", 0], "seed": int(c.get("seed") or 42), "steps": 8, "cfg": 1.0,
        "sampler_name": "euler", "scheduler": "beta", "positive": pos,
        "negative": ["16", 0], "latent_image": ["8", 1], "denoise": 1.0}}
    wf["12"] = {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}}
    wf["13"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}}
    wf["14"] = {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": float(FPS), "audio": ["13", 0]}}
    wf["15"] = {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": f"claudia/{c['id']}",
                                                      "format": "mp4"}}
    return wf

def submit(pdir: Path, c: dict) -> tuple[str, dict]:
    """Stage the inputs, build the workflow, submit to ComfyUI; return (prompt_id, workflow)."""
    check_capacity("h3")   # fail fast on an under-provisioned machine, before the hand-off
    teardown()      # kill any ComfyUI holding GPU memory from a previous render
    handoff()       # stop the Ollama service + wait for the render GPUs to free
    ensure_running()  # fresh ComfyUI process
    ref_image, ref_audio = _stage(pdir, c)
    wf = build_workflow(c, pdir, ref_image=ref_image, ref_audio=ref_audio)
    data = json.loads(_http("POST", "/prompt", {"prompt": wf,
                                                "extra_data": {"preview_method": "latent2rgb"}}))
    if "error" in data:
        raise ProviderError("ComfyUI rejected the workflow: " + json.dumps(data["error"])[:600])
    return data["prompt_id"], wf


def poll_status(prompt_id: str) -> dict:
    """One poll of /history/<id>; returns the entry ({} while the job is not recorded yet)."""
    data = json.loads(_http("GET", f"/history/{prompt_id}"))
    return data.get(prompt_id) or {}


def poll_wait(prompt_id: str, wait_s: float = 0.0, sleep=None) -> dict:
    """Poll until terminal or wait_s elapses; returns the history entry (or the last one
    seen). The caller downloads the output BEFORE tearing down ComfyUI (the file is
    fetched over HTTP from the running process)."""
    sleep = sleep or time.sleep
    t0 = time.time()
    entry = {}
    while True:
        entry = poll_status(prompt_id)
        status = entry.get("status") or {}
        if status.get("status_str") == "error":
            entry["_error"] = status.get("messages")
            return entry
        if status.get("completed"):
            return entry
        if wait_s and time.time() - t0 >= wait_s:
            return entry
        sleep(10)


def download_output(entry: dict, out: Path, save_node: str = SAVE_NODE) -> Path:
    """Fetch a save node's output file into `out`. Prefers `save_node` (the workflow's
    SaveVideo/SaveAudio id); if that produced nothing, scans all nodes' outputs for a
    file (providers with different save-node ids)."""
    def files_of(outs: dict) -> list:
        files = []
        for v in outs.values():
            if isinstance(v, list):
                files += [f for f in v if isinstance(f, dict) and f.get("filename")]
        return files
    files = files_of((entry.get("outputs") or {}).get(save_node) or {})
    if not files:
        for nid, outs in (entry.get("outputs") or {}).items():
            files = files_of(outs)
            if files:
                break
    if not files:
        raise ProviderError("ComfyUI finished but no save node produced a file: " + json.dumps(entry.get("outputs") or {})[:300])
    f = files[0]
    url = (base_url() + "/view?filename=" + f["filename"] + "&subfolder=" + f.get("subfolder", "")
           + "&type=" + f.get("type", "output"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(out, "wb") as fh:
        shutil.copyfileobj(r, fh)
    return out
