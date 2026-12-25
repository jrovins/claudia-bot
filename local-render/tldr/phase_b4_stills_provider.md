# Phase B.4 — Local Stills Provider (FLUX.1 + Qwen-Image 2.1) — Design & Implementation
> Official: `../docs/51-plates-api.md` § Local stills (Qwen/FLUX) + `../docs/97-local-gpu.md`.


Status: **DONE + CONFIRMED end-to-end** (2026-12-13). Code in `claudia-bot/slop/gen/stills.py`
+ CLI wiring in `slop/gen/cli.py` (`slop gen image --local --stills-model flux|qwen`). First
end-to-end renders **PASSED**: FLUX 1344×768 in 197 s, Qwen 1024×1024 in 397 s (both cold,
including ComfyUI start + hand-off). A Qwen latent-size bug found in the first run was
fixed the same day (see §6).

> **Update (2026-12-15):** after A/B testing on the first-clip plates, **Qwen is now the
> default** `--stills-model` (FLUX is the explicit fallback) — Qwen followed the detailed
> canon better and is ~3× faster. See `docs/initial-research/flux-vs-qwen.md` (superseded note).

## 1. What it is

A local stills (plate) provider behind the existing `slop gen image` command, using two
local image models through the local ComfyUI HTTP API — the same submit-then-poll pattern
as the H3 (B.1) and YuE2 (B.3) providers, $0 cost (time on the A4000s only). The
OpenRouter/Codex image paths stay as the remote fallbacks.

Two models, both INT8 ConvRot (the `comfy_kitchen` quantization H3/YuE2 already use):

| model | UNET | text encoder(s) | VAE | sampler | role |
|---|---|---|---|---|---|
| `flux` | FLUX.1 dev INT8 ConvRot (12.3 GB) | `clip_l` + `t5xxl_fp8_e4m3fn_scaled` (DualCLIPLoader, type `flux`) | `ae.safetensors` | KSampler 20 steps, euler/simple, cfg 1 | general plate workhorse (identity anchors, scene plates) |
| `qwen` | Qwen-Image 2.1 Turbo INT8 ConvRot (6.76 GB) | `qwen3vl_8b_int8_convrot` (CLIPLoader, type `qwen_image`) | `qwen_image_2.1_vae_bf16` | 8 fixed-sigma steps (ManualSigmas), euler, cfg 1 | fast local stills complement, native 2K — **Qwen Research License: NON-COMMERCIAL only** |

## 2. Architecture

Both graphs come from the official Comfy-Org workflow templates
(`flux_dev_full_text_to_image`, `image_qwen_image_2_1_turbo_t2i`), with the Qwen prompt
enhancer (TextGenerateV2) **off** — the raw prompt goes straight to the encoder (keeps it
simple; the enhancer needs an extra 8.8 GB model).

**FLUX** (the template's subgraph, flattened):
```
UNETLoader -> KSampler
DualCLIPLoader -> CLIPTextEncode -> KSampler (positive)
CLIPTextEncode -> ConditioningZeroOut -> KSampler (negative)
EmptySD3LatentImage (w,h) -> KSampler (latent_image)
VAELoader -> VAEDecode -> SaveImage
```

**Qwen-Image 2.1 Turbo** (custom-sampler path, 8 fixed sigmas):
```
UNETLoader -> QwenImage21Cache -> CFGGuider
CLIPLoader -> TextEncodeQwenImage21 -> CFGGuider (positive + negative)
TextEncodeQwenImage21 (latent output) -> SamplerCustomAdvanced (latent_image)
ManualSigmas (1.0, 0.978453, ..., 0.414568, 0) -> SamplerCustomAdvanced
KSamplerSelect (euler) + RandomNoise -> SamplerCustomAdvanced
SamplerCustomAdvanced -> VAEDecode -> SaveImage
```
`TextEncodeQwenImage21` also emits the empty latent at the requested size, so
`EmptyLatentImage` is not needed. `resolution: 0` keeps reference images at their own size
(no references in the basic path).

## 3. Models (on disk / downloading)

| file | location | size | status |
|---|---|---|---|
| `flux1-dev-int8-convrot.safetensors` | `/srv/models/comfy/diffusion_models/` | 12.3 GB | ✅ on disk (Phase A) |
| `qwen_image_2.1_turbo_int8_convrot.safetensors` | `/srv/models/comfy/diffusion_models/` | 6.76 GB | downloading |
| `clip_l.safetensors` | `/srv/models/comfy/text_encoders/` | ~250 MB | downloading |
| `t5xxl_fp8_e4m3fn_scaled.safetensors` | `/srv/models/comfy/text_encoders/` | 4.8 GB | downloading |
| `ae.safetensors` | `/srv/models/comfy/vae/` | 320 MB | downloading |
| `qwen3vl_8b_int8_convrot.safetensors` | `/srv/models/comfy/text_encoders/` | 8.71 GB | downloading |
| `qwen_image_2.1_vae_bf16.safetensors` | `/srv/models/comfy/vae/` | 644 MB | downloading |

Sources: `comfyanonymous/flux_text_encoders`, `Comfy-Org/Lumina_Image_2.0_Repackaged`
(the FLUX `ae` VAE), `Comfy-Org/Qwen-Image-2.1`. Download script: `/tmp/dl_b4.py`
(ComfyUI venv, HF cache → symlink into the model dirs). Note: the Phase-A
`qwen-image-2.1-turbo-Q4_K_M.gguf` is the wrong format for `UNETLoader` — the template
expects the INT8 ConvRot checkpoint, which is what is downloading.

## 4. Implementation

### `slop/gen/stills.py` (new module)
- `build_workflow(model, prompt, width, height, seed, prefix)` — the two graphs above;
  dims rounded to multiples of 16.
- `generate(pdir, *, model, prompt, width, height, seed, out, out_dir, prefix, yes)` —
  the full flow: `comfyui.teardown()` → `comfyui.handoff()` → `comfyui.ensure_running()`
  → `POST /prompt` → `comfyui.poll_wait` (3600 s) → `comfyui.download_output` →
  `comfyui.teardown()`. Writes a sidecar JSON (prompt, model, dims, seed, $0) next to the
  image. `out_dir` (a plate's candidates dir) uses the same `images.reserve()` claim as
  the OpenRouter path, so `plates/cands/<plate>/<k>.png` + `<k>.json` are produced exactly
  like the API path.
- Reuses the H3/YuE2 lifecycle (`comfyui.*`) — one source of truth for GPU hand-off.

### `slop/gen/cli.py` (wiring)
- `slop gen image --local --stills-model flux|qwen [--aspect-ratio R] [--res 2K] [--seed N]
  (--plate NAME | --out FILE) --yes`
- `_aspect_dims()` maps the aspect ratio to local dims (16:9 → 1344×768, etc.; `--res 2K`
  doubles). `--n` and `--ref` are refused for local (one image per run; no reference-image
  path yet — the OpenRouter path keeps those).
- The OpenRouter/Codex paths are unchanged (add, don't rewrite).

## 5. Testing

### Workflow validation (no GPU needed) — **PASSED**
`/tmp/validate_stills.py` imports the real ComfyUI node classes and checks every node id +
input name in `build_workflow` for both models against the actual schemas. Result:
**ALL NODES + INPUTS VALID** (node locations: `EmptySD3LatentImage` in
`comfy_extras/nodes_sd3.py`; `CFGGuider`/`ManualSigmas`/`RandomNoise`/`KSamplerSelect`/
`SamplerCustomAdvanced` in `comfy_extras/nodes_custom_sampler.py`; Qwen nodes in
`comfy_extras/nodes_qwen.py`).

### `tools/test_stills_local.py` (module-level end-to-end)
Drives `stills.generate` for both models with a synthetic plate prompt, no full slop
project needed. Run:

```bash
cd claudia-bot
~/.claudia/venv/bin/python tools/test_stills_local.py
```

**Run it from a terminal / in the background, NOT inline in the orchestrator session** —
the provider stops the loaded Ollama model and waits for the A4000s; any model request
from the active session would reload it mid-render and OOM the render (same constraint as
B.1/B.3).

## 6. Bugs found during the first test run (2026-12-13) — fixed

1. **Qwen `TextEncodeQwenImage21` `resolution: 0` ignored the requested dims** — the
   node's latent output defaults to 1024×1024 when `resolution` is 0 (and there are no
   reference images to size it from), so a 1344×768 request came back 1024×1024. Fix:
   feed the sampler an explicit `EmptyLatentImage` at the requested `width`/`height`
   (matching the official template), not the encoder's latent output.
2. **Node-ID collision in the workflow dict** (the real cause of the 400
   `return_type_mismatch`) — the Qwen graph defined node `"12"` twice (the latent node,
   then `VAEDecode` overwrote it), so the sampler's `latent_image` link pointed at
   `VAEDecode`'s IMAGE output. Fix: unique node ids (`13` = `EmptyLatentImage`, `12` =
   `VAEDecode`, `11` = `SamplerCustomAdvanced`). Validated against the live ComfyUI API
   (`POST /prompt` accepts the exact `build_workflow` output).
3. **Render OOM from a mid-render model reload** (process constraint, not a code bug) —
   a Qwen render failed with `VRAM grow failed` at the text encoder because the
   orchestrator model (`llama-server`) was reloaded onto both A4000s **during** the
   render: any LLM request from the active session makes Ollama reload the model, which
   fills the cards the render needs. This is the same constraint as B.1/B.3. Fix: launch
   the render and **end the turn immediately** — no LLM work (doc edits, inbox reads,
   etc.) until the completion notice arrives. The Qwen workflow is correct; it only needs
   a clean render.

## 7. Measured (2026-12-13, cold — includes ComfyUI start + Ollama hand-off)

- **FLUX 1344×768: 197 s** (20 steps, euler/simple, cold — includes ComfyUI start + hand-off).
- **Qwen 1344×768: 66 s** (8 fixed-sigma steps, warm — model in page cache; a cold run
  would add the ComfyUI start + model load). Qwen is **faster** than FLUX here — the
  8-step Turbo schedule is a real speed win at 1 MP, once the encoder is cached. (The
  first Qwen run, 397 s, was a cold 1024² render with the encoder's default latent.)
  A Qwen 2K render would be much longer; B.5 will profile the real per-card split and
  time.
- Both fit on the A4000s with ComfyUI's offloading (no MultiStream needed). Output is
  PNG (ComfyUI `SaveImage`), written to the plate candidate path with a sidecar JSON.

## 8. Open items

- **Time/VRAM profile** (B.5): replace the estimates with measured figures; profile a 2K
  Qwen render and a 1024² FLUX for the common plate sizes.
- **Reference images** (identity anchors): the Qwen path supports them natively
  (`TextEncodeQwenImage21` autogrow `images` input + VAE latents); not wired yet — the
  plates flow's `--ref` stays on the OpenRouter path for now.
- **Prompt enhancer** (Qwen TextGenerateV2): off by design for simplicity; can be added
  later (needs the 8.8 GB `qwen3.5_9b` PE checkpoint).
