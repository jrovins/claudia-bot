#!/usr/bin/env python
"""tools/test_h3_identity.py — H3 plate-identity test battery.

Renders the SAME clip (c02a: plate p007#10, song window audio/windows/c02a.wav,
124 frames, seed 42) four ways and measures face-region NCC of the rendered
frames against the start plate:

  baseline   Ref2VA, current clip prompt (the drift we are fixing)
  fl2va      MiniMaxH3ImageToVideo: plate = literal first frame; song window
             anchored via AddGuide(audio) at frame 0 (FL2VA has no audio input)
  identtext  Ref2VA + canon identity text in the prompt
  double     Ref2VA + AddGuide(plate, frame 0) + AddGuide(plate, frame 62)

Usage:  python tools/test_h3_identity.py [--only baseline,fl2va]
Runs from the claudia-bot repo root; needs the A4000s free (it handoffs Ollama
itself). ~13 min per render. Writes MP4s to /tmp/h3_identity/ + report.json.
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from slop.gen import comfyui
from slop.gen import store

PDIR = Path(os.path.expanduser("~/slop/projects/first-clip"))
OUT = Path("/tmp/h3_identity"); OUT.mkdir(exist_ok=True)
SEED = 42
W, H, LEN = 1344, 768, 124

IDENTITY = ("The woman: 23-year-old Caucasian American, angular diamond-shaped face, defined "
            "cheekbones, strong jawline, very fair pale skin with visible freckles on nose and "
            "cheekbones, calm blue eyes, glossy black blunt jaw-length bob with heavy straight "
            "bangs, ONE clay-orange streak through the bangs on her right side, a small flat "
            "clay-orange eight-pointed star hair clip above her left ear. "
            "Preserve her face, hair, streak and clip exactly as in <Picture 1>. ")

BASE_PROMPT = ('@Image1 sings @Audio1. She lip-syncs to @Audio1 exactly, every word in time: '
               '"I\'m driving with the windows down." Close-up of the woman from @Image1, she sings, '
               'looking out the windshield, then turns to the camera as the line ends. Warm dashboard '
               'light from below, cool city light through the windshield. One continuous shot, no cuts, '
               'no head turns. Only she sings. No text, letters or logos. The woman matches <Picture 1>.')

def stage(cid="c02a"):
    c = store.load(PDIR, cid)
    in_dir = comfyui.input_dir(); in_dir.mkdir(parents=True, exist_ok=True)
    start = store.absp(PDIR, c["start"])
    window = store.absp(PDIR, (c["window"] or {}).get("wav"))
    img = in_dir / "h3id_start.png"; aud = in_dir / "h3id_window.wav"
    shutil.copyfile(start, img); shutil.copyfile(window, aud)
    return img.name, aud.name

def base_nodes():
    return {
        "1":  {"class_type": "UNETLoader", "inputs": {"unet_name": comfyui.UNET, "weight_dtype": "default"}},
        "2":  {"class_type": "CLIPLoader", "inputs": {"clip_name": comfyui.CLIP_NAME, "type": "minimax"}},
        "3":  {"class_type": "VAELoader", "inputs": {"vae_name": comfyui.VIDEO_VAE}},
        "4":  {"class_type": "VAELoader", "inputs": {"vae_name": comfyui.AUDIO_VAE}},
        "5":  {"class_type": "LoadImage", "inputs": {"image": "{img}"}},
        "6":  {"class_type": "LoadAudio", "inputs": {"audio": "{aud}"}},
        "7":  {"class_type": "H3MultiStream", "inputs": {
            "model": ["1", 0], "enabled": True, "second_gpu": -1, "exchange": "host",
            "exchange_chunks": 0, "sparse_attention": False, "dynamic_vram": "keep",
            "vram_block_cache": False, "vram_reserve_gb": 2.0, "sparse_vsa": False,
            "weight_cache": True, "cache_ram_reserve_gb": 0.0}},
        "11": {"class_type": "KSampler", "inputs": {
            "model": ["7", 0], "seed": SEED, "steps": 8, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "beta", "positive": ["8", 0],
            "negative": ["16", 0], "latent_image": ["8", 1], "denoise": 1.0}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        "14": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": 24.0, "audio": ["13", 0]}},
        "15": {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": "h3id/{name}",
                                                     "format": "mp4"}},
        "16": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
    }

def wf_baseline(img, aud):
    wf = base_nodes()
    for v in wf.values():
        v["inputs"] = {k: (v2.replace("{img}", img).replace("{aud}", aud) if isinstance(v2, str) else v2)
                       for k, v2 in v["inputs"].items()}
    wf["8"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["2", 0], "prompt": BASE_PROMPT, "width": W, "height": H, "length": LEN,
        "ref_image_size": "match", "vae": ["3", 0], "audio_vae": ["4", 0],
        "ref_images": [["5", 0]], "ref_audios": [["6", 0]]}}
    return wf

def wf_fl2va(img, aud):
    wf = base_nodes()
    for v in wf.values():
        v["inputs"] = {k: (v2.replace("{img}", img).replace("{aud}", aud) if isinstance(v2, str) else v2)
                       for k, v2 in v["inputs"].items()}
    # FL2VA: plate = literal first frame (no audio input on this node)
    wf["8"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["2", 0], "vae": ["3", 0], "prompt": BASE_PROMPT, "width": W, "height": H,
        "length": LEN, "first_frame": ["5", 0]}}
    # anchor the song window as the soundtrack at frame 0
    wf["17"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
        "positive": ["8", 0], "latent": ["8", 1], "frame_idx": 0,
        "vae": None, "audio_vae": ["4", 0], "image": None, "audio": ["6", 0]}}
    # sampler + audio decode now take the guided conditioning
    wf["11"]["inputs"]["positive"] = ["17", 0]
    return wf

def wf_identtext(img, aud):
    wf = wf_baseline(img, aud)
    wf["8"]["inputs"]["prompt"] = IDENTITY + BASE_PROMPT
    return wf

def wf_double(img, aud):
    wf = wf_baseline(img, aud)
    # plate anchored at frame 0 and frame 62 (chained)
    wf["17"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
        "positive": ["8", 0], "latent": ["8", 1], "frame_idx": 0,
        "vae": ["3", 0], "audio_vae": None, "image": ["5", 0], "audio": None}}
    wf["18"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
        "positive": ["17", 0], "latent": ["8", 1], "frame_idx": 62,
        "vae": ["3", 0], "audio_vae": None, "image": ["5", 0], "audio": None}}
    wf["11"]["inputs"]["positive"] = ["18", 0]
    return wf

def wf_tagtest(img, aud):
    """baseline Ref2VA, but the prompt uses H3-native <Picture 1> / <Audio 1> tags
    (via comfyui.h3_prompt_tags) instead of OpenRouter @Image1 / @Audio1."""
    from slop.gen.comfyui import h3_prompt_tags
    wf = wf_baseline(img, aud)
    wf["8"]["inputs"]["prompt"] = h3_prompt_tags(BASE_PROMPT)
    return wf


VARIANTS = [("baseline", wf_baseline), ("fl2va", wf_fl2va),
            ("identtext", wf_identtext), ("double", wf_double),
            ("tagtest", wf_tagtest)]

def render(name, build):
    img, aud = stage()
    comfyui.teardown(); comfyui.handoff(); comfyui.ensure_running()
    wf = build(img, aud)
    pid = comfyui._http("POST", "/prompt", {"prompt": wf,
                                            "extra_data": {"preview_method": "latent2rgb"}})
    pid = json.loads(pid)["prompt_id"]
    print(f"[{name}] submitted {pid}", flush=True)
    t0 = time.time()
    entry = comfyui.poll_wait(pid)
    status = (entry.get("status") or {}).get("status_str") or "unknown"
    if status != "success":
        print(f"[{name}] FAILED: {json.dumps(entry.get('status', {}))[:500]}", flush=True)
        return None
    out = OUT / f"{name}.mp4"
    comfyui.download_output(entry, out)
    print(f"[{name}] done in {time.time()-t0:.0f}s -> {out}", flush=True)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(n for n, _ in VARIANTS))
    args = ap.parse_args()
    only = set(args.only.split(","))
    report = {}
    for name, build in VARIANTS:
        if name not in only:
            continue
        report[name] = render(name, build)
    json.dump({k: (str(v) if v else None) for k, v in report.items()}, open(OUT / "report.json", "w"), indent=1)
    print("report:", OUT / "report.json")

if __name__ == "__main__":
    main()
