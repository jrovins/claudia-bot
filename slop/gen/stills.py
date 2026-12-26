"""Local provider: stills (plates) through the local ComfyUI HTTP API (B.4).

Two local image models, both INT8 ConvRot (the comfy_kitchen quantization H3/YuE2 use):
  flux     FLUX.1 dev (12.3 GB) + clip_l + t5xxl-fp8 text encoders + ae VAE.
           20 steps, euler/simple — the general plate workhorse (identity anchors,
           scene plates).
  qwen     Qwen-Image 2.1 Turbo (6.76 GB) + qwen3vl-8b text encoder + qwen VAE.
           8 fixed-sigma steps (ManualSigmas) — native 2K, fast; the local stills
           complement (Qwen Research License: NON-COMMERCIAL only).

Same submit-then-poll pattern as the H3/YuE2 providers, $0 cost (time on the render GPUs).
The GPU hand-off and per-render ComfyUI lifecycle are shared (comfyui.py).

Env:
  SLOP_COMFYUI_URL / SLOP_COMFYUI_INPUT_DIR / SLOP_OLLAMA_HANDOFF_MODEL  (as in comfyui.py)
"""
from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path

from ..config import SlopError
from . import comfyui
from . import images
from . import store

MODELS = {
    "flux": {
        "unet": "flux1-dev-int8-convrot.safetensors",
        "clip_l": "clip_l.safetensors",
        "clip_g": "t5xxl_fp8_e4m3fn_scaled.safetensors",
        "vae": "ae.safetensors",
    },
    "qwen": {
        "unet": "qwen_image_2.1_turbo_int8_convrot.safetensors",
        "clip": "qwen3vl_8b_int8_convrot.safetensors",
        "vae": "qwen_image_2.1_vae_bf16.safetensors",
    },
}
SAVE_NODE = "9"                # SaveImage node id in the workflows below


def _dims(width: int, height: int) -> tuple[int, int]:
    """Round to multiples of 16 (FLUX) / 32 (Qwen); keep the aspect ratio."""
    def r(x, m):
        return max(m, int(round(x / m)) * m)
    return r(width, 16), r(height, 16)


ASPECT_DIMS = {"16:9": (1344, 768), "9:16": (768, 1344), "1:1": (1024, 1024),
               "3:2": (1216, 832), "2:3": (832, 1216), "4:3": (1152, 864), "3:4": (864, 1152)}


def _aspect_dims(aspect: str, res: str | None = None) -> tuple[int, int]:
    """Aspect ratio -> local stills dims (same table as the CLI); --res 2K scales 2K."""
    d = ASPECT_DIMS.get(aspect, (1344, 768))
    if res == "2K":
        d = (d[0] * 2, d[1] * 2)
    return d


def build_workflow(model: str, prompt: str, *, width: int = 1344, height: int = 768,
                   seed: int = 42, prefix: str = "claudia/plate",
                   refs: list[str] | None = None) -> dict:
    """Map a plate request onto the FLUX or Qwen-Image 2.1 Turbo graph (official
    Comfy-Org template topology, prompt enhancer off). `refs` is a list of
    ComfyUI input-dir filenames (Qwen only: wired into the encoder's `images`
    autogrow input; FLUX refuses refs)."""
    if model not in MODELS:
        raise SlopError(f"unknown local stills model {model!r} (use flux or qwen)")
    if not prompt.strip():
        raise SlopError("empty plate prompt")
    if refs and model == "flux":
        raise SlopError("FLUX.1 dev takes no reference images in this setup (Qwen does): "
                        "drop --ref, or use --stills-model qwen for an anchored plate")
    w, h = _dims(width, height)
    m = MODELS[model]
    if model == "flux":
        return {
            "1":  {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
            "2":  {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": m["clip_l"], "clip_name2": m["clip_g"],
                                                             "type": "flux", "device": "default"}},
            "3":  {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
            "4":  {"class_type": "CLIPTextEncode", "inputs": {"text": prompt.strip(), "clip": ["2", 0]}},
            "5":  {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
            "6":  {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
            "7":  {"class_type": "KSampler", "inputs": {
                "model": ["1", 0], "seed": seed, "steps": 20, "cfg": 1.0,
                "sampler_name": "euler", "scheduler": "simple",
                "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "denoise": 1.0}},
            "8":  {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9":  {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}},
        }
    # qwen: Turbo checkpoint, 8 fixed-sigma steps (the template's ManualSigmas schedule)
    wf = {
        "1":  {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "2":  {"class_type": "CLIPLoader", "inputs": {"clip_name": m["clip"], "type": "qwen_image", "device": "default"}},
        "3":  {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "4":  {"class_type": "TextEncodeQwenImage21", "inputs": {
            "clip": ["2", 0], "prompt": prompt.strip(), "negative_prompt": "", "vae": ["3", 0],
            "resolution": 1024}},
        "5":  {"class_type": "QwenImage21Cache", "inputs": {"model": ["1", 0], "device": "auto", "dtype": "default"}},
        "6":  {"class_type": "CFGGuider", "inputs": {"model": ["5", 0], "positive": ["4", 0], "negative": ["4", 1], "cfg": 1.0}},
        "7":  {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8":  {"class_type": "ManualSigmas", "inputs": {
            "sigmas": "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "13": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["10", 0], "guider": ["6", 0], "sampler": ["7", 0], "sigmas": ["8", 0],
            "latent_image": ["13", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "9":  {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": prefix}},
    }
    # reference images: LoadImage nodes wired into the encoder's `images` autogrow input
    if refs:
        if len(refs) > 16:
            raise SlopError(f"Qwen takes at most 16 reference images (got {len(refs)}): drop some --ref")
        images_dict = {}
        for i, fname in enumerate(refs):
            nid = str(20 + i)
            wf[nid] = {"class_type": "LoadImage", "inputs": {"image": fname}}
            key = f"image_{i + 1}"          # autogrow template names: image_1..image_16
            images_dict[key] = [nid, 0]
        wf["4"]["inputs"]["images"] = images_dict
    return wf


def _plate_lead(pdir: Path) -> dict[str, bool]:
    """plate -> does it show the lead (the board's plates[].lead; fallback: any used_by
    shot with lead_on_screen). The key for the flux/qwen split (flux = face workhorse,
    qwen = fast scene complement)."""
    from ..board.common import load_shots
    S = load_shots(pdir)
    lead: dict[str, bool] = {}
    for p in S.get("plates", []):
        key = p.get("plate")
        if not key or "~" in key:
            continue
        lead[key] = bool(p.get("lead"))
    for sh in S.get("shots", []):
        key = sh.get("plate")
        if key and key in lead and not lead[key] and sh.get("lead_on_screen"):
            lead[key] = True
    return lead


def generate_jobs(pdir: Path, jobs_file: Path, *, model: str, only: list[str] | None = None,
                 missing: bool = False, n: int | None = None, seed: int | None = None,
                 refs: list[Path] | None = None, yes: bool = False) -> dict:
    """Local plate batch (design: research/phase_d_local_plate_batch.md): run every local job
    (kind:"plate") of a plates/jobs.json file through the local stills provider — one --yes,
    one plate per render, resumable, $0. API jobs in the same file are skipped. `model` is flux | qwen (every plate) or auto (qwen for
    every plate — the default). `refs` (Qwen plates only): reference images for an
    identity anchor; FLUX plates skip them (text-canon) with a warning. Renders are
    serial (one ComfyUI process); plates are grouped by resolved model so the weights
    load once per model."""
    if model not in ("flux", "qwen", "auto"):
        raise SlopError(f"local batch model: flux, qwen or auto (auto: qwen for every plate — the default; "
                        "flux is the explicit fallback)")
    jobs = images.load_jobs(pdir, jobs_file)
    jobs = [j for j in jobs if j.get("kind") == "plate"]   # local batch renders the local/plate jobs only
    rows = images.plan_jobs(pdir, jobs, only=only, missing=missing)
    for r in rows:
        r["model"] = model if model != "auto" else "qwen"      # auto: qwen for every plate (the default)
    order = {"flux": 0, "qwen": 1}
    todo = sorted((r for r in rows if not r["skip"]), key=lambda r: (order[r["model"]], r["job"]))
    if not yes:
        lines = [f"{len(todo)} local job(s), {sum(r['n'] for r in todo)} image(s), $0 — time on the render GPUs"]
        for r in todo:
            ref_note = ""
            if refs:
                ref_note = " +refs" if r["model"] == "qwen" else " (FLUX: no refs, text-canon)"
            lines.append(f"  {r['plate']:<24} {r['model']:<5} {r['n']} image(s) {r['aspect']}{ref_note}")
        lines.append("next: re-run with --yes to render (launch from a terminal and go quiet while it runs; "
                     "re-run with --missing to continue if it stops)")
        return {"jobs_file": str(jobs_file), "jobs": [dict(r) for r in rows], "dry_run": True, "text": "\n".join(lines)}
    done: list[dict] = []
    failed: list[str] = []
    warnings: list[str] = []
    try:
        for r in todo:
            prompt = r["prompt"]            # plan_jobs already resolved it (job prompt or prompt_file)
            w, h = _aspect_dims(r["aspect"])
            plate_refs = refs if r["model"] == "qwen" else None
            if refs and r["model"] == "flux":
                warnings.append(f"{r['plate']}: FLUX takes no refs — rendered text-canon")
            for i in range(int(n or r["n"])):
                cseed = seed + i if seed is not None else None      # distinct seed per candidate
                res = None
                for attempt in (1, 2):
                    try:
                        res = generate(pdir, model=r["model"], prompt=prompt, width=w, height=h,
                                       out_dir=pdir / "plates" / "cands" / r["plate"], seed=cseed,
                                       refs=plate_refs, yes=True)
                        break
                    except SlopError as e:
                        # an orchestrator-model request mid-render reloads Qwen4 onto the render GPUs and
                        # OOMs the render. Two CUDA OOM strings: "out of memory" and "VRAM grow failed".
                        # A CUDA OOM mid-execution corrupts the CUDA context, so the retry must run on a
                        # FRESH ComfyUI process: teardown (kill the corrupted one) then handoff (make sure
                        # the orchestrator model is off the cards), then retry this candidate once.
                        if attempt == 1 and ("out of memory" in str(e) or "VRAM grow failed" in str(e)):
                            warnings.append(f"{r['plate']}: OOM mid-render (likely the orchestrator model "
                                            "reloaded) — teardown + hand-off + one retry")
                            comfyui.teardown()
                            comfyui.handoff()
                            continue
                        failed.append(f"{r['plate']}: {e}")
                        break
                if res:
                    done.append({"plate": r["plate"], "model": r["model"], "file": res["files"][0]})
    finally:
        comfyui.restore()   # handoff() stopped the Ollama service; bring it back (no-op if already up)
    lines = [f"{len(todo)} local job(s): {len(done)} image(s) rendered, $0 — time on the render GPUs"]
    for d in done:
        lines.append(f"  {d['plate']:<24} {d['model']:<5} {d['file']}")
    for f in failed:
        lines.append(f"  FAILED {f}")
    for wmsg in warnings:
        lines.append(f"  note: {wmsg}")
    lines.append("next: " + (f"re-run with --missing to continue ({len(failed)} failed) " if failed else "")
                 + "then plates sheet, then plates pick PLATE K …")
    return {"jobs_file": str(jobs_file), "jobs": [dict(r) for r in rows], "done": done, "failed": failed,
            "warnings": warnings, "text": "\n".join(lines)}


def _stage_refs(refs: list[Path]) -> list[str]:
    """Copy reference images into ComfyUI's input dir; return their input filenames
    (Qwen refs only — the encoder's LoadImage nodes read them from there)."""
    in_dir = comfyui.input_dir()
    sub = in_dir / "claudia"
    sub.mkdir(parents=True, exist_ok=True)
    names = []
    for i, r in enumerate(refs):
        r = Path(r)
        if not r.is_file():
            raise SlopError(f"reference image not found: {r}")
        name = f"plate-ref-{int(time.time())}-{i}{r.suffix.lower()}"
        shutil.copy2(r, sub / name)
        names.append(f"claudia/{name}")
    return names


def generate(pdir: Path, *, model: str, prompt: str, width: int = 1344, height: int = 768,
             seed: int | None = None, out: Path | None = None, out_dir: Path | None = None,
             prefix: str | None = None, refs: list[Path] | None = None, yes: bool = False) -> dict:
    """Local stills render: submit, poll, download the PNG, then tear down ComfyUI.
    $0 — time on the render GPUs only. `out` (explicit file) or `out_dir` (a plate's
    candidates dir: plates/cands/<plate>/, the <k>.png + sidecar are claimed like the
    OpenRouter path). `refs` (Qwen only): reference images for an identity anchor."""
    if out is None and out_dir is None:
        raise SlopError("say where the image goes: --plate NAME (plates/cands/NAME/<k>.png) or --out FILE")
    if not yes:
        raise SlopError(f"local {model} stills cost $0 but a few minutes on the render GPUs: show the "
                        "prompt to the user and re-run with --yes")
    # a fixed seed makes every render identical (diffusion is deterministic given a seed),
    # so the default is a fresh random seed per render, recorded in the sidecar
    seed = int(seed) if seed is not None else random.randrange(2**31)
    w, h = _dims(width, height)
    ref_names = _stage_refs(refs) if refs else None
    wf = build_workflow(model, prompt, width=w, height=h, seed=seed,
                        prefix=prefix or f"claudia/plate-{model}", refs=ref_names)
    comfyui.check_capacity(model)   # fail fast on an under-provisioned machine, before the hand-off
    comfyui.teardown()
    comfyui.handoff()
    comfyui.ensure_running()
    try:
        data = json.loads(comfyui._http("POST", "/prompt", {"prompt": wf}))
        if "error" in data:
            comfyui.teardown()
            raise SlopError("ComfyUI rejected the stills workflow: " + json.dumps(data["error"])[:600])
        prompt_id = data["prompt_id"]
        entry = comfyui.poll_wait(prompt_id, wait_s=3600)
        if entry.get("_error"):
            comfyui.teardown()
            raise SlopError("stills render failed: " + json.dumps(entry["_error"])[:600])
        if not (entry.get("status") or {}).get("completed"):
            comfyui.teardown()
            raise SlopError("stills render did not complete in time")
        side_doc = {"model": model, "prompt": prompt, "width": w, "height": h, "seed": seed,
                    "cost_usd": 0.0, "est_usd": 0.0, "provider": "local"}
        if refs:
            side_doc["refs"] = [str(r) for r in refs]
        if out is not None:
            o = Path(out)
            o.parent.mkdir(parents=True, exist_ok=True)
            o.with_suffix(".json").write_text(json.dumps(side_doc, indent=1), encoding="utf-8")
            dst = comfyui.download_output(entry, o, save_node=SAVE_NODE)
        else:
            dst = images.reserve(Path(out_dir), ".png", side_doc)     # claims <k>.json before the image
            comfyui.download_output(entry, dst, save_node=SAVE_NODE)
        comfyui.teardown()
        return {"files": [str(dst)], "model": model, "cost_usd": 0.0, "est_usd": 0.0,
                "width": w, "height": h}
    finally:
        comfyui.restore()   # handoff() stopped the Ollama service; bring it back (no-op if already up)
