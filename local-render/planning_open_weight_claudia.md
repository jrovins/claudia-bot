# Planning: Open-Weight Claudia Video Pipeline

## (Consolidated from v1–v6, 2026-12-08 → 2026-12-10)

**Target hardware:** 2× NVIDIA A4000 (16 GB VRAM each, no NVLink), 80 GB system RAM, **plus a single 8 GB GPU on a separate, network-accessible machine**

**Model research notes** (in `research/`): `docs/initial-research/research_yue2.md`, `docs/initial-research/research_minimax_h3.md`, `docs/initial-research/research_qwen_38_40.md`, `verify_h3_local.md`, `docs/initial-research/research_8gb_gpu.md`, `docs/initial-research/research_qwen35_9b.md`, `docs/initial-research/research_h3_image.md`, `docs/initial-research/research_qwen_image_21.md`, `verify_h3_multigpu.md`.

---

## 1. Recommended Model Stack

### Music Generation

**Primary: YuE2-3B (local)**
- ~3.58B AR–NAR MoT; CC BY-NC 4.0 + creator permission (monetizing outputs OK for individuals); ~11–14 GiB → fits a single A4000
- Full songs with vocals, 48 kHz stereo, up to ~5 min; ~2–4 min/song on A4000 (~71 s on a 4090)
- New capability: **editable ABC score** — the LLM can revise melody/chords/structure and re-render instead of re-rolling
- Quality: beats Suno v6 on WildSongBench (6.73 standard / 6.96 best-of-8 vs 6.56)
- Run via: PyTorch (official), yue2.cpp/GGUF (lighter), or ComfyUI
- Runs on one A4000 (time-muxed with stills when H3 is not using that card)

**Fallback (optional): Suno v6 API** — per song, if a track needs vocal timbre/production polish YuE2 can't hit. ~$10–30/song.

**Replaces:** MusicGen 3B (v1). MusicGen is dropped entirely.

### Video + Lip Sync (Singing Performer) — both A4000s

**Primary (fast/quality/2K): MiniMax H3 via API (Ref2VA mode)**
- character still + vocal stem (+ optional motion ref) → video of the character singing with native synced stereo audio
- Tiers: H3-Lite $0.025–0.04/s (768p), H3-Highspeed $0.06/s, H3 flagship $0.08/s (768p), $0.13/s (2K)
- Clips: 4–15 s, 24 fps, 32 kHz stereo; ≤9 image refs, ≤3 audio refs (free)
- 2K and smart-context (Context-IR) are **API-only**
- Cost per 100-shot film (~8 s/shot): **$20 (Lite) – $64 (flagship 768p) – $104 (2K)**
- License: API use is the clean path (avoids the weight-license US caveat)

**Local: MiniMax H3 Ref2VA on BOTH A4000s**
- Checkpoint: `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (20.97 GB) + VAEs (5.21 GB video + 0.61 GB audio) + text encoder
- **Default — Data-Parallel (safest):** two independent ComfyUI instances, one per GPU
  - `CUDA_VISIBLE_DEVICES=0 python main.py --port 8188` and `CUDA_VISIBLE_DEVICES=1 python main.py --port 8189`
  - **2× concurrent clip throughput** (2 clips at once); each GPU streams the ~20 GB DiT via dynamic VRAM
  - **Avoid `--use-sage-attention` and `--use-ck-attention`** (correlated with the #15760 reset bug)
- **Latency option — Comfy-H3-MultiStream** (bit-identical, ~1.70× dense on A4000):
  - `python main.py --cuda-device all` + install `martonsagi/Comfy-H3-MultiStream`
  - Transformer + VAE split, pinned-RAM weight cache, **no P2P/NVLink required**
  - No sparse attention on A4000 (SM86), so ~1.70× dense (not 2.25×)
  - 80 GB RAM sufficient (~20 GB DiT + ~13 GB encoder ≈ 33 GB cached in pinned RAM)
- **Launch flags:** `--cuda-device all` (or `0,1`); **do NOT use `--disable-dynamic-vram`** on 16 GB cards (the ~20 GB DiT needs streaming); `--disable-pinned-memory` only if you see abrupt OOM kills; `--highvram` only if the SP node requires it
- **Reset-bug mitigation (system-level):** kernel 7.1.8 + `iommu=pt` (GRUB) + NVIDIA driver 615.71.09 — reduces (does not eliminate) the #15760 hard-reset risk (~1/5 unstable-boot residual). Test the first run after each reboot.
- **Use local H3 for:** $0/offline/privacy/high-throughput batch renders and iterative re-renders
- **Skip:** vLLM-Omni DLO (needs 200+ GiB RAM), buqi SP (open 16 GB OOM, no published speedup), H3VM Fast mode (not bit-identical, Windows-tested only)
- **License caveat:** MiniMax H3 community license — **US local-use caveat**; API route is clean

**Local fallback (lowest priority): Wan 2.1 1.3B + LatentSync**
- Wan 2.1 1.3B (Apache 2.0, ~8 GB) generates the clip; LatentSync (~4 GB) syncs the mouth to the vocal stem
- Use when both H3 API budget and local H3 time are unavailable; accept the quality gap for B-roll
- (Wan 2.1 1.3B: 5 s @ 24 fps, 480×832 or 832×480, ~15–45 s per clip)

### Stills / Image Generation

**Primary (local): Qwen-Image 2.1 (Turbo) INT8 ConvRot**
- ~6.8 GB, fits one A4000, ~3× faster than FLUX, follows detailed canon well (verified on first-clip A/B)
- 7B DiT + Qwen3-VL 8B encoder; 8-step Turbo (CFG=1); native 2K; native RGBA; strong stylized/anime + in-image text
- **Up to 16 reference images** for identity anchoring
- GGUF Q4_K_M ≈ 10 GB (denoiser 4.2 GB + Q4 text encoder + VAE); INT8/FP8 ≈ 17 GB (offload via 80 GB RAM)
- **License: Qwen Research License — NON-COMMERCIAL only** (not Apache 2.0); resolve commercial licensing or use the API before production renders
- Optional: train a Claudia LoRA for Qwen-Image-2.1 (Unsloth, bf16, A4000-capable); community anime-consistency LoRAs as an interim

**Fallback (local): FLUX.1 dev (int8) ConvRot**
- 12.3 GB, spans both A4000s; drops small details (streak, clip, freckles) at length
- No native ref support (Kontext deferred)
- Proven identity-locked workhorse for drafts, iteration, and pixel-stable identity
- Character consistency: **LoRA fine-tune** on 30–50 Claudia reference images (from claudia.gallery) + **IP-Adapter** (1–2 refs)
- (FLUX generation parameters: 1024×1024, 28 steps, guidance 3.5; ~30–90 s per image)

**Future third model (later phase): Krea 2 or Boogu-Image-0.1** — candidates to evaluate after the first master.

**Hero plates (API): H3-Image OR Qwen-Image 2.1**
- H3-Image: $0.02–0.08/image, native 4K, up to 16 refs (feed 3–6 Claudia refs, prompt expander OFF)
- Qwen-Image 2.1: $0.016–0.04/image, native 2K, up to 10 refs
- Choose per shot: H3-Image for 4K/photoreal-leaning hero plates; Qwen-2.1 for stylized/2K/text/cutout plates
- 50 hero plates ≈ $2–4 (H3-Image) or less (Qwen-2.1)

**Drafts (8 GB remote): SDXL + light LoRA** — owns draft/thumbnail/scratch images

### LLM Orchestration

**Primary (local): Qwen4-35B-A3B (INT4 GGUF, PLE offloaded to RAM)**
- ~56B total / 3.8B active (MoE), Apache 2.0, 1M-token native context, multimodal
- ~22 GB INT4 in 32 GB; 20.5B PLE n-gram table → 80 GB RAM; ~100 tok/s at 38K context
- Benchmarks: DeepSWE v1.1 61.8, AutomationBench-AA 57.9
- Runtime: llama.cpp / Ollama (easiest) or vLLM/SGLang (throughput)
- `reasoning_effort: high` for agentic work

**8 GB remote: Qwen 3.5 9B (Q4_K_M) triage/captioning LLM**
- `Qwen/Qwen3.5-9B` (Apache 2.0, 9.65B dense, hybrid Gated-DeltaNet, 262K context, native image+video)
- Q4_K_M ≈ 5.7 GB; + 0.9 GB vision projector; fits 8 GB with headroom to ~32K context (cap there)
- Generation jump: beats Qwen 2.5 14B on MMLU-Pro (82.5 vs 55.1), GPQA (81.7 vs 48.0), IFEval (91.5); strong function-calling (BFCL-V4 66.1), native video understanding (VideoMME 84.5)
- Runtime: **Ollama `qwen3.5:9b`** (~6 GB) recommended; llama.cpp Q4_K_M GGUF as alternative (use pre-converted GGUFs — converter had a hybrid-layout bug, fixed Sep 2026); vLLM not viable on 8 GB
- Always-on background model for captioning, EDL bookkeeping, frame/clip triage while local Qwen4-35B does agentic work

**Runner-up (local): Qwen3.8-27B INT4 (~14–16 GB)** — stronger raw coding scores (SWE-bench Pro 61.7, Terminal Bench 73.0), 262K ctx, slower.

### 8 GB Remote GPU (dedicated parallel worker)

A single 8 GB GPU on a separate, network-accessible machine. It runs in **parallel** with the A4000s (no local VRAM contention), absorbing the small workloads that would otherwise time-mux on the A4000s.

**Candidate roles (pick one dedicated role per box):**
- **Audio-analysis server** (top pick): demucs + wav2vec2 + faster-whisper + librosa
- **Triage/captioning LLM**: Qwen 3.5 9B Q4_K_M (~5.7 GB + 0.9 GB vision)
- **Depth-map server**: Depth-Anything-V2-Small
- **Draft-image server**: SDXL (+ light LoRA)

If there is only one 8 GB box, prioritize the **audio-analysis server** or the **Qwen 3.5 9B LLM** as its primary role (both are top-value); the depth and draft-image servers are secondary. Wire a job relay (simple HTTP/queue) between the machines.

### Unchanged from v1–v5

| Component | Tool | Home |
|---|---|---|
| Stem separation | demucs | **8 GB remote** |
| Word alignment | wav2vec2 CTC | **8 GB remote** |
| Beat map | librosa | **8 GB remote** (CPU) |
| Word verification | faster-whisper | **8 GB remote** |
| Depth maps | Depth-Anything-V2-Small | **8 GB remote** |
| Render engine | JS + headless Chromium + ffmpeg | local CPU |
| 3D / mesh | Blender, TripoSG | local |
| Head mattes | SAM2 | local / 8 GB |

---

## 2. GPU Scheduling Plan

No NVLink → time-mux local workloads; the 8 GB remote box runs in **parallel** (no local VRAM contention).

```
LOCAL — A4000 #1 (16 GB):
  • H3 Ref2VA local (data-parallel instance 1, OR MultiStream rank 0)
  • OR Qwen4-35B-A3B INT4 (~22 GB) when not running H3
  • OR YuE2-3B music / FLUX.1 / Qwen-2.1 (time-muxed)

LOCAL — A4000 #2 (16 GB):
  • H3 Ref2VA local (data-parallel instance 2, OR MultiStream rank 1)
  • OR FLUX.1 dev int8 stills (~13 GB)
  • OR YuE2-3B music / Qwen-2.1 (time-muxed)

REMOTE — 8 GB GPU (separate machine, parallel):
  • Triage/captioning LLM: Qwen 3.5 9B Q4_K_M (~5.7 GB + 0.9 GB vision)
  • Audio-analysis server: demucs + wav2vec2 + faster-whisper + librosa
  • Depth-map server: Depth-Anything-V2-Small
  • Draft-image server: SDXL (+ light LoRA)
  (pick one dedicated role per box)

NETWORK — APIs (fast/quality/2K path):
  • H3 Ref2VA singing clips (768p or 2K, Context-IR)
  • H3-Image hero plates (4K, 3–6 refs)
  • Qwen-Image 2.1 hero plates (2K, up to 10 refs, $0.016–0.04)
  • Network-bound → overlaps with all local phases
```

**Two operating modes:**
- **Mode A — Hybrid (recommended for production):** H3 API for the bulk of video (fast, 2K); local H3 on **both** A4000s (data-parallel) for $0/offline/privacy/high-throughput batch; local FLUX + Qwen-2.1 for stills; API hero plates; 8 GB box for audio/depth/drafts + Qwen 3.5 9B triage. Fast, ~$20–104/film + a few dollars for hero plates.
- **Mode B — Fully local ($0):** local H3 on **both** A4000s (data-parallel, 2 clips at once) for offline/privacy/iterative renders; local FLUX + Qwen-2.1 for stills; everything else as above. No per-second cost.

Notes:
- **Data-parallel is the default** for local H3 (lowest risk, 2× throughput). Use **MultiStream** when single-clip latency matters (iterating on one hero clip).
- The 80 GB RAM does heavy work: H3 streaming (~20 GB DiT) + Qwen4 PLE (~20.5 GB) + MultiStream pinned-RAM cache (~33 GB, if used) + audio analysis + Chromium. Budget ~50–65 GB peak; comfortable (the 80 GB is the key enabler).
- **Power:** two A4000s = ~600 W GPU load — ensure PSU headroom.
- **Do NOT use `--disable-dynamic-vram`** on 16 GB cards.
- When H3 is running on both A4000s, stills/music/LLM time-mux on whichever card is free, or use the 8 GB box / API for those tasks.

---

## 3. Implementation Plan

### Phase A: Setup (Week 1)
1. **System-level reset-bug mitigation:** install kernel 7.1.8 + NVIDIA driver 615.71.09, add `iommu=pt` to GRUB (`/etc/default/grub` → `GRUB_CMDLINE_LINUX` → `sudo update-grub` → reboot). Verify with `dmesg | grep -i iommu` and `nvidia-smi`.
2. Install runtimes: ComfyUI 0.43+ (H3 local R2V nodes + HTTP API + Qwen-Image-2.1 nodes), Ollama (Qwen4 + Qwen 3.5 9B), PyTorch (YuE2), vLLM/SGLang (optional)
3. **Install the multi-GPU node:** `git clone https://github.com/martonsagi/Comfy-H3-MultiStream ComfyUI/custom_nodes/ComfyUI-H3-MultiStream` (for the latency option); keep data-parallel as the default
4. Download local models:
   - FLUX.1 dev int8: ~13 GB
   - Qwen-Image 2.1 (Turbo) GGUF Q4_K_M: ~10 GB
   - SDXL: ~5 GB (for the 8 GB box)
   - YuE2-3B: ~7 GB (BF16) or GGUF
   - Qwen4-35B-A3B INT4 GGUF: ~22 GB
   - H3 Ref2VA pruned INT8: 20.97 GB + H3 text encoder (~11–16 GB) + H3 VAEs (5.21 + 0.61 GB)
   - Wan 2.1 1.3B + LatentSync (fallback): ~4 GB
   - **Total local: ~80–90 GB**
5. Set up the **8 GB remote box**: Qwen 3.5 9B (Ollama `qwen3.5:9b`) + audio-analysis OR depth OR SDXL draft server; wire a job relay
6. Train/refresh Claudia LoRA (30–50 refs) for FLUX.1; optionally a Qwen-Image-2.1 consistency LoRA
7. Set up MiniMax API key + H3 Ref2VA API wrapper + H3-Image API wrapper; optionally an Alibaba Model Studio key for Qwen-Image 2.1 API
8. Wire YuE2 into the song path (lyrics + style → song; expose editable score to the LLM)

### Phase B: Pipeline Integration (Weeks 2–3)
9. Replace the Suno call with YuE2 local generation
10. Wire **both** H3 video paths: API (primary/fast) and local (data-parallel default / MultiStream latency); pick per shot by budget/privacy/2K need
11. **Test the local H3 multi-GPU setup carefully:**
    - First, data-parallel (two instances, one per GPU), **without** sage/CK attention — confirm both run cleanly
    - Then MultiStream (`--cuda-device all`) for single-clip latency — confirm bit-identical output
    - **Test the first run after each reboot** (highest #15760 risk); monitor power/temps
12. Wire the stills paths: local FLUX (identity-locked) + local Qwen-2.1 (multi-ref/2K/text/cutout) + API hero plates
13. Qwen4-35B-A3B in the orchestration layer; Qwen 3.5 9B on the 8 GB box for background triage/captioning
14. Move audio analysis + depth to the 8 GB box
15. Add the YuE2 score-edit loop (LLM critiques song → edits ABC score → re-render)
16. End-to-end test: 10–15 s clip (API + local data-parallel + MultiStream) + 30 s song + a few hero plates

### Phase C: First Full Video (Weeks 4–6)
17. YuE2 song (1–3 min) with LLM score revision
18. 10–20 H3 Ref2VA singing clips — API flagship 768p for hero, local (both A4000s, data-parallel) for $0/iterative/batch
19. Local FLUX + Qwen-2.1 stills + API hero plates + 8 GB SDXL drafts
20. Render with the existing JS/Chromium engine; review; iterate

### Phase D: Optimization (Week 7+)
21. Benchmark local H3 multi-GPU on the A4000s: data-parallel throughput vs MultiStream single-clip latency; decide the default
22. Tune the stills split: FLUX vs Qwen-2.1 vs API hero plates per shot class
23. Tune the 8 GB box role (Qwen 3.5 9B LLM vs audio vs depth vs draft) based on what bottlenecks
24. Tune Qwen4 `reasoning_effort` per task class (low for EDL bookkeeping, high for creative direction)
25. If 2K video is needed: H3 2K API tier for hero shots only
26. **Resolve Qwen-Image-2.1 commercial licensing** before production renders (non-commercial only)
27. Confirm H3/H3-Image local US license terms before depending on local use

---

## 4. Model Download Summary

| Model | Size (download) | VRAM (runtime) | Home |
|---|---|---|---|
| FLUX.1 dev (int8) | ~13 GB | ~12–14 GB | A4000 (fallback stills) |
| Qwen-Image 2.1 (Turbo) | ~10 GB (GGUF Q4_K_M) | ~10 GB (Q4) / ~17 GB (INT8/FP8) | A4000 (primary stills) |
| SDXL (fp16) | ~5 GB | ~7–8 GB | 8 GB remote (drafts) |
| Claudia LoRA | ~250 MB | (applied to FLUX/Qwen-2.1) | — |
| YuE2-3B | ~7 GB (BF16) or GGUF | ~11–14 GB | A4000 (music) |
| Qwen4-35B-A3B (INT4 GGUF) | ~22 GB | ~22 GB (+ PLE in RAM) | A4000 (orchestration) |
| Qwen 3.5 9B (Q4_K_M) | ~6 GB | ~5.7 GB (+0.9 GB vision) | 8 GB remote (triage) |
| H3 Ref2VA pruned INT8 | 20.97 GB | ~20 GB DiT (streamed) | both A4000s (data-parallel) |
| H3 text encoder (int8_convrot) | ~11–16 GB | (part of H3) | both A4000s |
| H3 VAEs (video + audio) | 5.21 + 0.61 GB | (part of H3) | both A4000s |
| Wan 2.1 1.3B | ~3 GB | ~8 GB | A4000 (fallback) |
| LatentSync | ~1 GB | ~4 GB | A4000 (fallback) |
| demucs / wav2vec2 / faster-whisper / librosa | ~3 GB | ~2 GB (or CPU) | 8 GB remote |
| Depth-Anything-V2-Small | ~1 GB | ~2 GB | 8 GB remote |
| **Total local** | **~80–90 GB** | | |

### Cost & Time (final, v6)

| Metric | Final value |
|---|---|
| Music per song | $0 local (YuE2) |
| Video per 100-shot film | $0 local (both A4000s, data-parallel) or $20–104 API |
| Hero plates | $0 local (FLUX/Qwen-2.1) or ~$0.016–0.08/image API (H3-Image or Qwen-2.1) |
| Stills (local) | $0 local (FLUX + Qwen-2.1) |
| LLM orchestrator | $0 local (Qwen4) |
| 8 GB remote LLM | $0 local (Qwen 3.5 9B) |
| Audio / depth | $0 on 8 GB remote (parallel) |
| Local video speed | 2× throughput (data-parallel) / ~1.70× per clip (MultiStream) |
| **Total API per film** | **$0 (fully local) – ~$108 (hybrid)** |

Time: local H3 is now **2× faster in throughput** (data-parallel, 2 clips at once) and **~1.70× faster per clip** (MultiStream) vs the earlier single-card setup — still slower than the API, but the $0 local path is meaningfully more practical for batch/iterative work.

---

## 5. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| H3 multi-GPU hard-reset bug (#15760) | Medium | High | Use **data-parallel** default (avoids concurrency trigger); kernel 7.1.8 + iommu=pt + driver 615.71.09 (reduces to ~1/5 unstable boots); avoid sage/CK attention; test first run after each reboot |
| No Ampere (A4000) validation for the multi-GPU nodes | Medium | Medium | All benchmarks are Ada/Blackwell; test on the A4000s before relying on the speedup numbers; fall back to single-GPU if unstable |
| No sparse attention on A4000 (SM86) | High | Low | MultiStream capped at ~1.70× dense (not 2.25×); acceptable |
| No FP8 on A4000 (SM86) | High | Low | Use INT8 ConvRot (works); FP8 paths unavailable |
| 600 W GPU load (2× A4000) | Low | Medium | Ensure PSU headroom; monitor temps/power |
| H3 local host-RAM OOM (pinned memory) | Low | Medium | 80 GB gives headroom; `--disable-pinned-memory` only if abrupt OOM kills |
| Do NOT use `--disable-dynamic-vram` on 16 GB | — | High | Use dynamic VRAM streaming for the ~20 GB DiT |
| vLLM-Omni DLO infeasible (needs 200+ GiB RAM) | High | Low | Skip; use ComfyUI data-parallel/MultiStream |
| H3/H3-Image local US license caveat | Medium | Medium | Use API for production; confirm local license terms; apply for commercial license if needed |
| H3-Image local won't fit (33.1B, ~135 GB) | High | Low | Use H3-Image via API only; keep FLUX/Qwen-2.1 local |
| Qwen-Image-2.1 non-commercial license | High | Medium | Use for internal/dev; obtain Qwen commercial license, or route commercial stills through the Qwen API / FLUX / H3-Image API |
| H3-Image photoreal drift on stylized character | Medium | Medium | Use H3-Image for hero plates, FLUX+LoRA / Qwen-2.1 for stylized drafts |
| H3 character identity drift across shots | Medium | High | Fixed reference set; H3-Image (3–6 refs) or Qwen-2.1 (up to 10 refs) for hero plates |
| Character inconsistency (local stills) | Medium | High | Invest in LoRA training; use IP-Adapter; manual selection |
| YuE2 vocal quality on pop genre | Medium | Medium | Editable score loop; Suno API fallback per song |
| YuE2 NC license | Low | Low | Fine for individual creator; license available for products |
| Qwen4 PLE offload stability on 80 GB RAM | Low | Medium | INT4 GGUF + Ollama; fall back to Qwen3.8-27B INT4 |
| Qwen 3.5 9B only fits at 4-bit on 8 GB | Low | Low | Q4_K_M is comfortable; cap context at ~32K; use pre-converted GGUFs |
| H3 API pricing/availability changes | Low | Medium | Wan 2.1 1.3B + LatentSync local fallback |
| 15 s clip cap vs 30–90 s Seedance | Medium | Medium | Cut longer shots from multiple H3 clips; Seedance API for rare long takes |
| 8 GB box demucs tightness on long tracks | Low | Low | Chunk with `--segment`; keep batch length moderate |
| Production time too long | High | Medium | Accept 3–5 weeks per film; parallelize where possible |

---

## 6. Bottom Line

- **Music is solved locally.** YuE2-3B runs on one A4000, beats Suno v6 on public benchmarks, and adds editable-score iteration. MusicGen is dropped; Suno becomes an optional per-song fallback.
- **Lip-synced video is solved two ways.** MiniMax H3 Ref2VA does exactly what earlier audio-copy tricks did — character singing with native synced stereo — via a cheap API ($0.025–0.13/s), and now also **locally on both A4000s** (data-parallel, 2× throughput; MultiStream, ~1.70× per clip). Wan 2.1 1.3B + LatentSync remains the $0 lowest-priority fallback.
- **Stills are richer than v1.** Local Qwen-Image 2.1 (Turbo, ~3× faster than FLUX, 16 refs, 2K/text/cutout) is the primary, with FLUX.1 dev + Claudia LoRA + IP-Adapter as the proven identity-locked fallback. Hero plates come from the H3-Image or Qwen-2.1 API ($0.016–0.08/image).
- **The LLM jumps two generations.** Qwen4-35B-A3B (Apache 2.0, 1M context, ~100 tok/s, multimodal) fits the hardware with PLE offloaded to RAM and replaces Qwen 2.5 14B decisively. Qwen 3.5 9B runs as the always-on triage LLM on the 8 GB box; Qwen3.8-27B is the runner-up.
- **The 8 GB remote GPU is a force multiplier.** On a separate machine it runs in parallel and absorbs the small workloads — best as an audio-analysis server, with the Qwen 3.5 9B triage LLM, depth maps, and SDXL drafts as strong alternatives.
- **Net effect:** the pipeline is fully local-capable at $0 (slower on video, now 2× faster in throughput) or a fast hybrid at ~$108/film (video API + hero plates) — with the 80 GB RAM as the key enabler for local H3 and the 8 GB box removing the small parallel workloads from the A4000s.
- **Caveats to manage:** the H3 multi-GPU reset bug (mitigated, data-parallel default), no-Ampere validation, H3/H3-Image local US license coverage, Qwen-Image-2.1 non-commercial license, and 600 W power. 2K and smart-context remain API-only.

---

## 7. Porting Plan: claudia-bot → local open models

The cloned `claudia-bot` repo (branch `Local-Claudia`, v0.3.7, MIT) is a working reference implementation of the whole pipeline. **The port is "add a local provider behind the existing abstraction," not a from-scratch build.** Full analysis: `docs/initial-research/repo_claudia_bot_local_port.md`.

**Reuse as-is (no new code):**
- Audio pipeline (`slop/audio/`): htdemucs stems, wav2vec2 alignment, whisper, beat map, sections, hits — this is our 8 GB remote audio-analysis server.
- Render engine (`engine/` + `slop/render/`): JS/Chromium, OFL fonts, data-driven off `shots.json`/`edl.json`.
- `avsync` (`slop/sync/avsync.py`): lip-sync check + divergence cut — works directly on H3 takes.
- GPU relay (`slop/gpu/` + `bin/gpu-worker.sh`): a working two-machine relay (use `direct` mode on our LAN instead of the Cloudflare tunnel).
- Board/EDL/review/taste, jobs/ledger/gates, and all data contracts.

**Add (the actual work), on the `Local-Claudia` branch:**
1. **`local`/`comfyui` provider** — new client in `slop/gen/` (submit `POST /prompt`, poll `GET /history`, download). Wire into `clips.submit(provider="local")` and `images.py`; add `--provider local` to the CLI.
   - Video: H3 Ref2VA (image ref + audio ref → native lip sync), data-parallel across both A4000s.
   - Stills: FLUX.1 dev int8 + LoRA and Qwen-Image 2.1 (Turbo) GGUF.
   - Music: YuE2-3B (prompt → `song.wav` + `lyrics.txt`), replacing the Lyria/OpenRouter path.
2. **Local LLM** — Qwen4-35B-A3B (Ollama) orchestrator (hard steps async at highest thinking effort), Qwen 3.5 9B (Ollama) triage on the 8 GB box.
3. **H3 GPU profile** in `slop/gpu/profiles.py` (pinned ComfyUI + H3 checkpoint env, atomic install, smoke test) — makes the currently "documented only" `video-local` profile real.
4. **Time/VRAM gate** — replace the spend-gate/`ledger` cost logic with a local throughput/VRAM estimate (the `models.py` price-estimate pattern becomes a time-estimate pattern).

**Keep as the API path / fallback:** H3-Image + Qwen-Image 2.1 hero plates (2K/fast), and the existing OpenRouter/Higgsfield providers when local H3 is too slow.

**Acceptance test:** `bin/setup.sh` → `slop doctor` → a Quick-tier end-to-end run, with a mocked ComfyUI client test in `tests/fixtures/gen/` (the existing pattern) and a local-provider integration test under a VRAM cap. The repo's mocked test suite (`pytest -q`) is the safety net.

**Phased fit (maps onto the existing Phase A–D):**
- Phase A (Setup): clone on `Local-Claudia`, `bin/setup.sh`, install the local models, add the H3 GPU profile.
- Phase B (Integration): add the `local`/`comfyui` provider (video first, then stills, then music); wire `project.json models`; add the time/VRAM gate.
- Phase C (First video): a Quick-tier end-to-end local run; validate avsync on H3 takes.
- Phase D (Optimization): data-parallel both-A4000 H3, MultiStream for latency, 8 GB relay for audio/depth.

---

## 8. Reference: details from earlier versions

Pertinent content from v1–v5 not carried verbatim into the latest (v6) body, kept here for completeness.

**From v1:**
- Claudia LoRA training recipe: rank 16, 1500–3000 steps, ~2–4 h on a single A4000, ~250 MB .safetensors output (v6 says "30–50 refs" only).
- FLUX generation parameters: 1024×1024, 28 steps, guidance 3.5.
- Wan 2.1 1.3B output specs (still the local fallback): 5 s @ 24 fps, 480×832 or 832×480, ~15–45 s per clip.
- CogVideoX-5B (int8) as a local video fallback: 5B, MIT, ~8–10 GB int8, 6 s @ 8 fps, ~30–60 s per clip (never explicitly dropped; superseded by H3).
- Audio-analysis VRAM figures: demucs ~2 GB (or CPU), wav2vec2 ~1 GB (or CPU), Depth-Anything-V2-Small ~2 GB, faster-whisper ~1 GB (or CPU).
- v1 risks (folded into §5): character inconsistency (mitigate with LoRA + IP-Adapter + manual selection) and production time (accept 3–5 weeks per film; parallelize).
- v1's "Wan 2.1 14B (int8) hero-shot option": ~16–20 GB, needs both A4000s, "skip initially" — superseded by H3 (no local 14B upgrade path; the upgrade path is the H3 2K tier).
- v1's "MusicGen 3B" and "Qwen2.5 14B" recommendations are superseded (YuE2 and Qwen4-35B-A3B respectively) and not kept as current.

**From v2:**
- Qwen3.8-27B runner-up benchmarks: SWE-bench Pro 61.7, Terminal Bench 73.0, 262K context.
- Risk: H3 API pricing/availability changes (Low/Medium) — mitigated by the Wan 2.1 1.3B + LatentSync local fallback (folded into §5).
- YuE2 runtimes: PyTorch (official), yue2.cpp/GGUF (lighter), ComfyUI.
- Superseded note: v2's "keep Qwen 2.5 14B as an ultra-light background model" role was replaced by Qwen 2.5 7B INT4 on the 8 GB box (v3), then Qwen 3.5 9B (v4).

**From v3:**
- H3 local download sources: `Comfy-Org/MiniMax-H3` or `Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot`; text encoder `qwen3vl_32b_minimax_h3_int8_convrot` (or NVFP4-AWQ); mixed INT4/INT8 quant ≈ 15 GB as the VRAM-headroom option.
- ComfyUI HTTP API endpoints for local H3: `POST /prompt`, `GET /history`, `/ws`, `/view` (Forge Neo as alternative).
- Superseded note: v3's 8 GB triage LLM was Qwen 2.5 7B INT4; v4 replaced it with Qwen 3.5 9B Q4_K_M.
- Superseded note: v3's single-card local H3 (~20+ min/clip, ~30+ h/film, "do NOT split across both A4000s") was replaced in v6 by both-A4000 data-parallel (2× throughput) / MultiStream (~1.70× per clip).

**From v4:**
- Qwen4-35B-A3B benchmarks: DeepSWE v1.1 61.8, AutomationBench-AA 57.9.
- Qwen 3.5 9B benchmarks: MMLU-Pro 82.5 (vs Qwen 2.5 14B's 55.1), GPQA 81.7 (vs 48.0), IFEval 91.5, BFCL-V4 66.1, VideoMME 84.5.
- Qwen 3.5 9B runtime notes: +0.9 GB vision projector; use pre-converted GGUFs (converter hybrid-layout bug fixed Sep 2026); vLLM not viable on 8 GB.
- H3-Image spec: 33.1B DiT + Qwen3-VL-32B encoder, 6-step CFG-distilled, native 4K (16 MP) in <10 s; $0.022 (1K) – $0.069 (4K) t2i, $0.079 (4K, 3-ref edit); feed 3–6 refs, prompt expander OFF.
- H3-Image local revisit conditions: best 16 GB fit is a Q4 GGUF DiT + RAM-offloaded encoder; revisit if a 48 GB GPU, a US license, or a quality Claudia LoRA for H3-Image appears.
- FLUX stills framing: v4 explicitly positions FLUX as the workhorse for the "stylized pop-singer aesthetic" (v5/v6 rephrase as "pixel-stable identity").

**From v5:**
- Qwen-Image 2.1 spec detail: 7B DiT + Qwen3-VL 8B encoder, 8-step Turbo (CFG=1); GGUF Q4_K_M ≈ 10 GB (denoiser 4.2 GB + Q4 text encoder + VAE); INT8/FP8 ≈ 17 GB (offload via 80 GB RAM).
- Qwen-Image 2.1 LoRA training option: Unsloth, bf16, A4000-capable; community anime-consistency LoRAs as an interim.
- Older Qwen-Image / Qwen-Image-Edit (20B) are Apache 2.0 but too large to fit — licensing context for the Qwen-2.1 non-commercial caveat.
- v5 risk: Qwen-2.1 INT8/FP8 slightly over 16 GB — use GGUF Q4_K_M (~10 GB) or `enable_model_cpu_offload()` with the 80 GB RAM.
- Qwen 3.5 9B detail: 9.65B dense, hybrid Gated-DeltaNet, Ollama `qwen3.5:9b` (~6 GB).
- Superseded note: v5's single-card local H3 was replaced in v6 by both-A4000 data-parallel (2× throughput) / MultiStream (~1.70× per clip).

---

## 9. Document history

| Version | File | Date | Key change |
|---|---|---|---|
| v1 | `planning_open_weight_claudia.md` | 2026-12-08 | Initial open-weight plan — FLUX.1 + LoRA stills, Wan 2.1 1.3B + CogVideoX video, LatentSync lip sync, MusicGen/Suno music, Qwen 2.5 14B orchestration, two-A4000 time-muxed scheduling, ~40 GB downloads, $30–80/film API cost. |
| v2 | `planning_v2.md` | 2026-12-08 | Newer models — YuE2-3B replaces MusicGen (local music, beats Suno v6), MiniMax H3 Ref2VA API becomes the video/lip-sync primary (Wan+LatentSync demoted to fallback), Qwen4-35B-A3B replaces Qwen 2.5 14B (Qwen3.8-27B runner-up), H3-Image optional API upgrade; video moves to API, cost $20–104/film. |
| v3 | `planning_v3.md` | 2026-12-08 | Verified local H3 feasibility on a single A4000 (pruned INT8 20.97 GB checkpoint + RAM offload; do NOT split across both cards — ComfyUI #15760 reset bug), added an 8 GB remote GPU for parallel audio/depth/SDXL-draft/Qwen 2.5 7B triage; hybrid (API + local) vs fully-local ($0, ~30+ h/film) operating modes. |
| v4 | `planning_v4.md` | 2026-12-09 | Qwen 3.5 9B (Q4_K_M) replaces Qwen 2.5 7B as the 8 GB triage LLM; H3-Image promoted to the recommended hero-plate path (API only, ~$2–4 per 50 plates; won't fit locally). |
| v5 | `planning_v5.md` | 2026-12-09 | Added Qwen-Image 2.1 (Turbo) GGUF Q4_K_M as a local stills complement to FLUX (2K, up to 10 refs, RGBA, stylized/text; non-commercial license) plus a cheaper Qwen-2.1 API hero-plate option ($0.016–0.04/image). |
| v6 | `planning_v6.md` | 2026-12-10 | Local H3 moves to BOTH A4000s — data-parallel (two ComfyUI instances, 2× throughput) as default and Comfy-H3-MultiStream (~1.70× per clip, bit-identical) for latency; system-level #15760 mitigation (kernel 7.1.8, iommu=pt, driver 615.71.09); A4000 caveats (no sparse attention, no FP8, no Ampere validation, 600 W load). |

**Post-v6 refinements folded into this consolidated document:**
- **v6.1** (2026-12-11): added §7 — porting plan for the `claudia-bot` repo (branch `Local-Claudia`): reuse audio/render/avsync/relay as-is, add a `local`/`comfyui` provider (H3 video, FLUX.1/Qwen-Image 2.1 stills, YuE2 music) + local LLMs + H3 GPU profile + time/VRAM gate. See `docs/initial-research/repo_claudia_bot_local_port.md`.
- **2026-12-15**: stills section updated — Qwen-Image 2.1 Turbo is now the primary local stills model (first-clip A/B verdict); FLUX is the fallback; Krea 2 / Boogu-Image-0.1 noted as future third-model candidates.
