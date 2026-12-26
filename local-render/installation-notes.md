# Installation Notes — ComfyUI, H3, and the Local Stack
> Official: `../docs/96-setup-and-hardware.md` § Local GPU stack.


Running install record for the main machine (2× RTX A4000 16 GB, 80 GB RAM, Ubuntu, kernel
7.0.0-48, NVIDIA driver 580.196.07). What is installed, exactly how, how it was verified, and
what to install next. Companion docs: `docs/design-implementation/model-management.md` (GPU hand-off rules),
`tldr/next-steps.md` (phases).

## 1. ComfyUI (installed 2026-12-12)

| Item | Value |
|---|---|
| Location | `~/ComfyUI` (git checkout) |
| Version | **0.46.0** (commit `6e6edc661`) |
| venv | `~/ComfyUI/venv` — uv, **Python 3.12.16** |
| torch | **2.15.0+cu132** (CUDA 13.2), both A4000s visible |
| Launch | `cd ~/ComfyUI && venv/bin/python main.py --listen 127.0.0.1 --port 8188` |

Install steps (as performed):
1. `cd ~/ComfyUI && uv venv --python 3.12 venv`
2. `uv pip install --python venv/bin/python -r requirements.txt`
   - **Gotcha:** without `--python`, uv resolved the *home* venv (`~/.venv`) as the active
     environment and installed there. Always pass `--python venv/bin/python` (or set
     `VIRTUAL_ENV`) when working in `~/ComfyUI`.
3. Verify: `venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
   → `2.15.0+cu132 True`, `device_count() == 2`.

## 2. ComfyUI-H3-MultiStream node (installed 2026-12-12)

| Item | Value |
|---|---|
| Location | `~/ComfyUI/custom_nodes/ComfyUI-H3-MultiStream` |
| Version | **1.0.0** (commit `f2a39fa`) |
| License | GPL-3.0-only (node pack; ships **no** model weights) |
| Requires | ComfyUI ≥ 0.35.0 (have 0.46.0 ✓), Python ≥ 3.12 (have 3.12.16 ✓), no extra deps |
| Nodes | `H3MultiStream`, `H3MSGPUSet`, `H3MSTextEncoderCache`, `H3MSVAECache`, `H3MSVAESplitDecode`, `H3MSReleaseResources` |

Install steps (as performed):
1. Cloned into `~/ComfyUI/custom_nodes/` (moved there from the project dir on 2026-12-12).
2. Verified: boot ComfyUI, query `GET /object_info` → all six `H3MS*` nodes register, alongside the
   native `MiniMaxH3ReferenceToVideo` (Ref2VA) and the full H3 node set (1136 node types total).

## 3. H3 checkpoints (downloaded 2026-12-12)

Source: `Comfy-Org/MiniMax-H3` on Hugging Face. Stored on `/srv` (4.4 TB free) and **symlinked**
into `~/ComfyUI/models/` (ComfyUI follows the symlinks; verified via `GET /models/{type}`).

| File | Path under `/srv/models/comfy/MiniMax-H3/` | Size |
|---|---|---|
| DiT (pruned INT8 ConvRot, Ref2VA) | `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 20,970,379,616 B (19.5 GiB) |
| video VAE (fp16) | `vae/minimax_h3_video_vae_fp16.safetensors` | 5,207,808,496 B (4.8 GiB) |
| audio VAE (fp32) | `vae/minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 B (0.6 GiB) |
| text encoder (INT8 ConvRot) | `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27,141,342,152 B (25.3 GiB) |

Total: ~51 GB.

Download command (parallel, resumable):
```bash
base=/srv/models/comfy/MiniMax-H3
mkdir -p $base/{diffusion_models,vae,text_encoders}
for rel in   diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors   vae/minimax_h3_video_vae_fp16.safetensors   vae/minimax_h3_audio_vae_fp32.safetensors   text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors; do
  curl -L --fail --retry 3 -C - -o "$base/$rel.part"     "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/$rel" &
done
wait
# rename .part -> final
```

Symlink command (as performed):
```bash
for d in diffusion_models vae text_encoders; do
  mkdir -p ~/ComfyUI/models/$d
  for f in /srv/models/comfy/MiniMax-H3/$d/*.safetensors; do
    ln -sfn "$f" ~/ComfyUI/models/$d/$(basename "$f")
  done
done
```

Verification (as performed): boot ComfyUI, `GET /models/diffusion_models`,
`/models/text_encoders`, `/models/vae` → all four H3 files listed.

## 4. Ollama (pre-existing; env noted 2026-12-12)

Service `ollama` (systemd, user `ollama`), `OLLAMA_HOST=127.0.0.1:11434`. Service env:
`CUDA_VISIBLE_DEVICES=1,2` (both A4000s), `OLLAMA_CONTEXT_LENGTH=65536`,
`OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_GPU_OVERHEAD=1GB`,
**`OLLAMA_KEEP_ALIVE=10m`** (added 2026-12-12).

Models relevant to this project: `qwen3.8-mtp-draft3` (13 GB; this session's model; uses both
A4000s at 64k context), `qwen3.5-9b-prime` (6.6 GB; 8 GB-box triage stand-in). GPU hand-off rules:
`docs/design-implementation/model-management.md`.

## 5. Verification status

| Check | Status |
|---|---|
| venv torch + CUDA, 2× A4000 visible | ✅ 2026-12-12 |
| MultiStream node registers (6 `H3MS*` nodes) | ✅ 2026-12-12 |
| H3 checkpoints present + visible to ComfyUI | ✅ 2026-12-12 |
| **H3 smoke test (5 s Ref2VA clip, BOTH A4000s via MultiStream)** | ✅ DONE 2026-12-12 — 11 min 22 s end-to-end (weight-cache fill 150 s + 8 steps × ~30 s + VAE decode); 1344×768 24 fps MP4 with video+audio; both GPUs active (2 ranks, host exchange, 31.5 GiB moved/step); RAM peak well under 80 GB |
| `iommu=pt` in GRUB + reboot | ⏳ PENDING — required for the #15760 multi-GPU mitigation before using both cards for one render |

### 5.1 Smoke test result (2026-12-12)

- Workflow: `smoke_h3_workflow.json`, run via `h3_smoke.py` (API submit/poll/download).
- Output: `smoke_h3_00001_.mp4` — 5.17 s, 1344×768, h264 + aac stereo (32 kHz), 24 fps.
- MultiStream: 2 ranks (cuda:0 primary + cuda:1), `exchange: host`, 50 blocks split, 28/28 heads per
  rank; ~30 s/step warm (37,736 tokens); weight cache 18.04 GiB pinned in RAM (150 s to fill, then
  warm for subsequent prompts in the same process).
- **Key finding — H3 generates its own soundtrack:** with a test-tone reference audio, the output
  audio was a *generated vocal track* (sounded like a Spanish-language song), not a copy of the
  tone. H3's Ref2VA uses the reference audio as a conditioning signal and *sings* to it; the mouth
  follows the generated audio. This is exactly why the production flow needs the claudia-bot
  `avsync` check: measure how long the generated audio tracks the real song window, then cut at the
  divergence point (the "no lip-sync-model fallbacks: cut away instead" rule).
- Two workflow bugs found and fixed during the test (KSampler needs a MODEL not a GUIDER; `negative`
  needs a real CONDITIONING — empty-text `CLIPTextEncode`).

### 5.2 Model downloads (2026-12-12, Phase A)

| Model | Source | Location | Status |
|---|---|---|---|
| Qwen-Image 2.1 Turbo Q4_K_M (4.0 GB) | unsloth/Qwen-Image-2.1-Turbo-GGUF | `/srv/models/comfy/diffusion_models/` | ✅ DONE |
| FLUX.1 dev INT8 ConvRot (11.5 GB) | AX1Y2JP/FLUX.1-dev-INT8-ConvRot | `/srv/models/comfy/diffusion_models/` | ✅ DONE (12 GB) |
| Qwen4-35B-A3B (UD-Q4_K_M, 35 GB) | unsloth/Qwen4-35B-A3B-GGUF (2 shards) + `ollama create` | `/srv/models/ollama/` as `qwen4-35b-a3b:latest` | ✅ DONE 2026-12-13 — loads ~30 s, generates correctly. (Ollama updated 0.40.19 → 0.40.22; the library `qwen4:latest` pull keeps EOF-dying at ~902 MB, so the HF-shards + `ollama create` workaround was used.) |

Also done: claudia-bot `setup.sh --minimal` → `~/.claudia/` (Python 3.13.18 venv, deps,
chromium, cloudflared 2026.12.0); `slop doctor` passes (only warning: OPENROUTER_API_KEY not
set, expected — going local).

## 6. Future installs (planned, not yet done)

Order follows `tldr/next-steps.md` phases.

### 6.1 FLUX.1 dev int8 + Claudia LoRA (Phase A, stills)
- Checkpoint: FLUX.1-dev int8 (~12 GB) → `/srv/models/comfy/flux/`, symlink into
  `~/ComfyUI/models/diffusion_models/` (or `unet/` depending on ComfyUI's FLUX loader).
- Claudia LoRA: trained per the v1 recipe (rank 16, 1500–3000 steps) → `~/ComfyUI/models/loras/`.
- Verify: one 1024×1024 generation (28 steps, guidance 3.5) on a single A4000.

### 6.2 Qwen-Image 2.1 Turbo GGUF Q4_K_M (Phase A, stills)
- ~9–10 GB → `/srv/models/comfy/qwen-image-2.1/`, symlink into
  `~/ComfyUI/models/diffusion_models/` (GGUF loader).
- License note: Qwen Research License — **non-commercial only** (commercial use needs a separate
  agreement). Keep the API path for commercial hero plates.
- Verify: one 2K generation; one 10-reference edit.

### 6.3 Qwen4-35B-A3B INT4 via Ollama (Phase A, orchestrator LLM)
- `OLLAMA_MODELS=/srv/models/ollama` (move the Ollama store off the NVMe root when doing this).
- Pull the INT4 GGUF (~22 GB; the 20.5B PLE n-gram table offloads to the 80 GB RAM).
- Verify: ~100 tok/s at 38K context; a long async reasoning call at the highest thinking effort.

### 6.4 n8n Queue Mode stack (Phase A.4, orchestrator)
- Docker compose: `n8n` main + `postgres` + `redis`; named volumes `claudia_n8n_*`; one labeled
  worker on the main machine (second worker on the 8 GB box in Phase C).
- Route resume webhooks through the main instance (`N8N_ENABLE_WORKER_WEBHOOKS` off); one Wait
  node per approval.
- Verify: a workflow that submits a dummy job, waits, and resumes across the worker.

### 6.5 8 GB remote box (Phase C — deferred, machine not set up yet)
- OS update; Ollama `qwen3.5:9b`; audio-analysis profile (htdemucs + wav2vec2 + faster-whisper +
  librosa); optional SDXL draft + Depth-Anything-V2-Small; joins the n8n worker pool over the LAN.

### 6.6 claudia-bot toolkit (Phase A.3)
- `cd claudia-bot && bin/setup.sh` (uv venv, pinned deps, fonts, chromium) → `slop doctor`.
- `SLOP_HOME=~/.claudia`, `SLOP_PROJECTS=~/slop/projects`.
- Then Phase B: the `local`/`comfyui` provider on the `Local-Claudia` branch.

## 7. Document changes log

- **2026-12-12 (initial):** ComfyUI 0.46.0 + venv (Py 3.12.16, torch 2.15.0+cu132);
  ComfyUI-H3-MultiStream 1.0.0 node; H3 checkpoints (51 GB) on `/srv` + symlinks; Ollama env
  noted (KEEP_ALIVE=10m added); future installs 6.1–6.6 planned.
- **2026-12-12 (smoke test):** H3 Ref2VA 5 s clip on both A4000s via MultiStream — success in
  11 m 22 s; output MP4 verified; finding: H3 generates its own soundtrack (avsync needed in the
  production flow); KSampler workflow bugs fixed.
