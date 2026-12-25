# Model & GPU Management Scheme
> Official: `../docs/96-setup-and-hardware.md` § Local GPU stack.


How the models and the two A4000s are shared between the Ollama LLMs (this session + the
orchestrator) and the ComfyUI H3 video generation. Written 2026-12-12; the H3 smoke test and all
H3 runs depend on the rules below.

## 1. The hardware and the conflict

- Two RTX A4000 (16 GB each), no NVLink, 80 GB RAM.
- **Ollama** serves the LLMs. Its systemd service is configured with:
  - `CUDA_VISIBLE_DEVICES=1,2` (both A4000s)
  - `OLLAMA_CONTEXT_LENGTH=65536` (64k context)
  - `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_GPU_OVERHEAD=1GB`
  - `OLLAMA_KEEP_ALIVE=10m` (added 2026-12-12)
- The model this design/porting session runs on is **`qwen3.8-mtp-draft3`** (13 GB weights). With a
  64k context it uses **~28 GB total** (15.3 GB + 13.2 GB across both cards) — weights + a large KV
  cache + the MTP draft model. It **cannot fit on one 16 GB card** at this context, so Ollama splits
  it across both.
- **H3 (pruned INT8 Ref2VA)** needs **~21 GB of VRAM across both cards** plus the 80 GB RAM offload.
  Both cards must be essentially free.

**The conflict:** while `qwen3.8-mtp-draft3` is loaded, both A4000s are occupied, so H3 cannot run.
The two workloads are mutually exclusive on the GPUs.

## 2. The management rule

**The LLM is resident; H3 borrows the GPUs by unloading the LLM first.**

- The Ollama **service** stays up always (auto-start is fine — an idle service costs no VRAM).
- A loaded **model** is what holds VRAM. So the control point is the *loaded model*, not the service.
- Before any H3 run: **`ollama stop qwen3.8-mtp-draft3`** (frees both A4000s).
- After H3 finishes: the next Ollama request **auto-reloads** the model (the service is still up). No
  manual start needed.
- `OLLAMA_KEEP_ALIVE=10m` means an idle session frees the GPUs within 10 minutes on its own, so the
  LLM is not permanently resident between uses.

Why 10m (not 5m): this session makes steady LLM calls with gaps between turns; 5m would cause
frequent unload/reload cycles (a 13 GB disk load each time). 10m is a better balance — idle GPUs
within 10 min, but no thrashing during active work.

## 3. Why not pin Ollama to one GPU

You *could* set `CUDA_VISIBLE_DEVICES=1` to force Ollama onto a single A4000, but **only if the
context is cut** so 13 GB weights + KV cache fit in 16 GB. With the 64k context needed for this
session, it won't fit on one card. So: keep Ollama on both cards when loaded; just unload it before
H3. (When we later switch to Qwen4-35B-A3B, we can re-tune the context and possibly pin it — that is a
v7+ decision.)

## 4. Automating the GPU hand-off (the workflow owns the GPU)

The n8n workflow (or a small pre-job script) does the hand-off, so no human step is needed:

1. **Pre-job:** `ollama stop qwen3.8-mtp-draft3` (and any other loaded model) — frees both A4000s.
2. **Run:** submit the H3 job to ComfyUI (`POST /prompt`), poll `GET /history` (the Wait-node pattern).
3. **Post-job:** (optional) nothing — the next Ollama request reloads the model automatically.

This slots into the existing "submit → wait → resume" n8n shape as one node before the ComfyUI submit.
The 8 GB remote box (Phase C, deferred) will later take audio/depth/draft jobs, but it does **not**
change this hand-off — it has no claim on the A4000s.

## 5. Model install locations (recap)

| Model | Where | Size |
|---|---|---|
| H3 DiT (pruned INT8 ConvRot, Ref2VA) | `/srv/models/comfy/MiniMax-H3/diffusion_models/` | ~20.97 GB |
| H3 video VAE (fp16) | `/srv/models/comfy/MiniMax-H3/vae/` | ~5.21 GB |
| H3 audio VAE (fp32) | `/srv/models/comfy/MiniMax-H3/vae/` | ~0.61 GB |
| H3 text encoder (INT8 ConvRot) | `/srv/models/comfy/MiniMax-H3/text_encoders/` | ~17 GB |
| FLUX.1 dev int8 + LoRA | `/srv/models/comfy/` (to add) | ~12 GB + LoRA |
| Qwen-Image 2.1 Turbo GGUF Q4_K_M | `/srv/models/comfy/` (to add) | ~9–10 GB |
| Qwen4-35B-A3B INT4 (Ollama) | Ollama store (`OLLAMA_MODELS=/srv/models/ollama`) | ~22 GB |
| Qwen 3.5 9B (Ollama) | Ollama store (`qwen3.5-9b-prime` already present) | ~6.6 GB |
| qwen3.8-mtp-draft3 (Ollama, this session) | Ollama store | 13 GB |

ComfyUI finds the H3 models via a symlink from `/srv/models/comfy/MiniMax-H3/*` into
`~/ComfyUI/models/` (diffusion_models, vae, text_encoders).

## 6. Standing checklist before an H3 run

1. `ollama stop qwen3.8-mtp-draft3` (and confirm both A4000s are free: `nvidia-smi`).
2. H3 checkpoints are in place (DONE 2026-12-12: `/srv/models/comfy/MiniMax-H3/`, symlinked into
   `~/ComfyUI/models/`, verified visible to ComfyUI).
3. Start ComfyUI (`~/ComfyUI/venv/bin/python main.py --listen 127.0.0.1 --port 8188`).
4. Submit the H3 job; poll; download.
5. (Optional) `ollama stop` is not needed after — the next Ollama call reloads the model.

## 7. Open / future

- **Switch to Qwen4-35B-A3B** (v7+): re-tune context, possibly pin to one A4000 if it fits; the
  hand-off rule stays the same (unload the LLM before H3).
- **8 GB box (Phase C):** once set up, it takes audio/depth/draft jobs off the main machine but does
  not affect the A4000 hand-off.
- **2nd NVMe:** not coming soon; models stay on `/srv` (SATA). If it arrives, move the large
  checkpoints there for faster load times.
