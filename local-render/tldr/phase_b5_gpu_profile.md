# Phase B.5 — GPU Profile + Time/VRAM Gate — Design & Implementation
> Official: `../docs/97-local-gpu.md` § Measured profile + `../docs/96-setup-and-hardware.md` § Local GPU stack.


Status: **DONE** (2026-12-13). Measured on this machine (2× A4000 16 GB, no NVLink, 80 GB RAM,
driver 580.196.07, no `iommu=pt` yet). Tool: `claudia-bot/tools/gpu_profile.py` (one process
per job: render in the main thread, a sampler thread polls nvidia-smi every 5 s and records
peak MiB per 16 GB card). Raw data: `/tmp/gpu_profile.csv`.

## 1. Measured profile (2026-12-13)

| job | request | wall (incl. hand-off + cold ComfyUI start) | peak A4000-1 | peak A4000-2 |
|---|---|---|---|---|
| **H3** | 124 frames, 1344×768, ref-to-video | **750 s** (~12.5 min) | 15460 MiB | 13269 MiB |
| **YuE2** | 30 s song | 86 s (cold) | 15293* | 13253* |
| **YuE2** | 45 s song | 65 s | 4229 | 189 |
| **YuE2** | 60 s song | 76 s | 4325 | 189 |
| **YuE2** | 90 s song | 76 s | 4549 | 189 |
| **FLUX** | 1344×768, 20 steps | 447 s (cold) | 15477 | 13274 |
| **Qwen-Image 2.1** | 1344×768, 8 sigmas | 85 s | 15285 | 211 |

\* The YuE2 30 s row is skewed: it ran cold with the orchestrator model still on the cards at
start, so the sampler caught the ~15.3/13.3 GB Ollama baseline, not YuE2's own peak. The warm
rows (45–90 s) show YuE2's real footprint: **~4.5 GB on one A4000**, flat from 45 s to 90 s.

## 2. What the numbers mean

- **H3 spans both A4000s** (15.5 + 13.3 GB). It is the only job that needs both cards free
  for the whole render — hence the hard constraint: no orchestrator-model request during an
  H3 render (any one reloads it onto both cards → OOM). Cold wall time ~12.5 min, matching
  the B.1 smoke test.
- **FLUX also spans both cards** (15.5 + 13.3 GB): the 12.3 GB UNET + 4.8 GB T5-XXL fp8 don't
  fit one 16 GB card, so ComfyUI splits them. Cold wall time ~7.5 min.
- **Qwen-Image 2.1 fits one card** (15.3 GB on A4000-1, 211 MiB on A4000-2): the 6.8 GB UNET +
  8.8 GB encoder ≈ 15.6 GB fits one card. Fastest still (85 s).
- **YuE2 fits one card** (~4.5 GB) and is fast (65–76 s for 45–90 s songs). VRAM is flat up to
  90 s — the autoregressive plan + 32-step codec sampling don't grow with song length in this
  range. A 3–5 min full song is untested; the flat trend suggests it still fits, but B.5's
  gate should treat >90 s as unverified.
- **The 15.3/13.3 GB baseline on both cards is the orchestrator model** (qwen3.8-mtp-draft3,
  this session). `handoff()` stops it before every render; the peaks above are the render's
  own allocations (the sampler started after hand-off confirmed the cards were free).

## 3. Time/VRAM gate (the hardening)

The providers already refuse to render when the cards aren't free (`comfyui.handoff()` polls
nvidia-smi until both 16 GB cards are under 2 GB, or times out). B.5 adds the measured
figures as the standing estimates, replacing the placeholders:

- `slop/gen/clips.py` — local H3 take: `est_min = 4 if warm else 12` → measured **~12.5 min
  cold** (kept: 12 cold / 4 warm; the warm figure is the render alone, without the cold
  ComfyUI start + weight fill).
- `slop/gen/yue2.py` — `EST_MIN = {"clip": 3, "full": 12}` → measured **~1.5 min for 30–90 s
  songs (warm)**; the 12-min "full" estimate was a placeholder, real cold is ~1.5 min for a
  30 s song. Updated to measured values.
- `slop/gen/stills.py` — no estimate was needed ($0, no budget gate), but the measured
  times (FLUX ~7.5 min cold, Qwen ~1.5 min) are recorded here for the user's expectation.

The VRAM gate itself is the existing `handoff()`/`teardown()` pair: it refuses to submit when
the A4000s aren't free, and the per-render ComfyUI lifecycle prevents leaked VRAM from a
failed render. No new gate code is needed — the measured figures confirm the existing
thresholds (2 GB free per card) are correct.

## 4. Constraints confirmed (all re-verified 2026-12-13)

1. **No orchestrator-model request during an H3 or FLUX render** — both span the A4000s; a
   mid-render LLM request reloads the model onto both cards → OOM. Launch the render with
   `bash()` and **end the turn**; no LLM work until the completion notice.
2. **YuE2 and Qwen stills are session-safe** — they fit one card and tolerate the
   orchestrator model on the other (the 45–90 s YuE2 rows ran with the model loaded).
3. **`iommu=pt` + driver 615.71.09 still pending** — the H3 multi-GPU reset bug (ComfyUI
   #15760) is mitigated by kernel 7.1.8 + `iommu=pt` + driver 615.71.09; the machine is on
   kernel 7.0.0-48 + driver 580.196.07 with no `iommu=pt`. Sustained multi-GPU H3 needs the
   reboot.

## 5. Total-VRAM generalization (2026-12-26)

The peaks above are **total VRAM across the render GPUs**, and that is the only thing that
matters: ComfyUI/PyTorch span every visible card. The generalization (implemented in
`slop/gen/comfyui.py::check_capacity` + `slop/gpu/config.py::total_vram_mib`):

| job | total VRAM needed | 2×16 | 2×24 | 24+16 | 24+8 | single 32 | single 24 | single 16 |
|---|---|---|---|---|---|---|---|---|
| H3 | ~28.7 GiB | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| FLUX | ~28.8 GiB | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| Qwen | ~15.5 GiB | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| YuE2 | ~4.5 GiB | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

So the render GPUs are not tied to a specific model, count, or size — any combination of
cards (NVIDIA for now; non-NVIDIA detection is a later step) works as long as the total
VRAM covers the job. A sub-16 GB card in the combo must be selected explicitly
(`SLOP_GPU_INDICES` / `SLOP_GPU_UUIDS`) since auto-detect picks the ≥ 16 GB cards.

**Single 32 GB card (step 2):** passes via total VRAM (32 ≥ 28.7), no code change. The H3
workflow's `second_gpu: -1` = "all visible GPUs", and the H3-MultiStream node pack runs
the model **unsplit** when only one usable GPU is present (`multistream/gpus.py`). A single
24 GB card passes Qwen/YuE2 but the gate refuses H3/FLUX (24 < 28.7).

**Smallest single GPU (step 3):** whole setup (clips included) = **32 GB** (H3/FLUX ~29 GiB
total; 24 is short); stills + song only = **16 GB** (Qwen ~15.5, YuE2 ~4.5). The gate already
enforces this — no code adjustment; it refuses an over-capacity job before the hand-off and
names the shortfall.

**TODO (deferred, later):** non-NVIDIA detection — replace the `nvidia-smi` layer
(`config._all_gpus`, `comfyui._gpu_busy`/`_foreign_gpu_apps`, `gpu_env` CUDA_VISIBLE_DEVICES)
with a vendor-neutral probe. The capacity gate is already vendor-neutral (reads total VRAM
only).

## 6. Open items

- **YuE2 full-song render (3–5 min)**: untested; the flat VRAM trend to 90 s suggests it
  fits, but confirm before relying on it.
- **H3 warm re-render**: the 750 s is cold; a warm re-render (ComfyUI already up, weights
  cached) would be faster — measure if the ~4 min warm estimate is ever needed.
- **`iommu=pt` + driver upgrade**: still pending (Phase 0 reboot).
