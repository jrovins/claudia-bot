# Analysis: Making Claudia Videos with Entirely Open-Weight Models
## (Consolidated from v1–v6, 2026-12-08 → 2026-12-10)

**Target hardware:** 2× NVIDIA A4000 (16 GB VRAM each, no NVLink), 80 GB system RAM, plus a single 8 GB GPU on a separate, network-accessible machine

This document consolidates six successive analyses (v1–v6, 2026-12-08 → 2026-12-10) of how to make Claudia videos using entirely open-weight models. It tracks the evolution from the v1 baseline (FLUX.1 / Wan 2.1 + LatentSync / MusicGen 3B / Qwen 2.5 14B) through the introduction of YuE2, MiniMax H3, Qwen4, Qwen 3.5 9B, Qwen-Image 2.1, and the multi-GPU H3 strategy, ending at the v6 state. Superseded recommendations are noted briefly where they have historical value; all pertinent facts, specs, VRAM figures, license notes, and feasibility verdicts are retained. Research notes referenced throughout live in `docs/initial-research/`.

---

## 1. What the Current Claudia Pipeline Uses

The Claudia pipeline (as documented at claudia.gallery and in the claudia-bot repo) uses these proprietary or API-only components:

| Component | Current Model/Service | Open-Weight? |
|---|---|---|
| Image generation | Midjourney v8.2, GPT Image 2.5/2.6, Flux.2 Pro (via API) | ❌ (Flux.2 Pro is API-only; FLUX.1 dev is open) |
| Video generation | Seedance 2.5, Kling, Veo, Wan 3.0 (via Higgsfield/Replicate API) | ❌ (Wan 2.1 is open; Wan 3.0 is not) |
| Music/song generation | Suno v6, Lyria | ❌ |
| Audio analysis (stems, alignment, beat map) | demucs, wav2vec2, librosa, faster-whisper | ✅ All open |
| Depth estimation | Depth-Anything-V2-Small | ✅ Apache 2.0 |
| 3D / mesh | Blender, TripoSG, GPT-6 Astra (Blender agents) | ✅ Blender; TripoSG open |
| Lip sync | Seedance 2.5 audio-copy trick (no separate model) | ❌ (relies on proprietary video model) |
| Coding agent / orchestration | Claude Code (Opus 5.5 / Fable 5.2), Codex | ❌ |
| Render engine (kinetic type, 2.5D parallax, transitions) | JavaScript + headless Chromium + ffmpeg | ✅ All open |
| Character consistency | Midjourney prompt + reference image pasted per take | ❌ (relies on Midjourney) |

**Summary:** The render engine, audio analysis, and depth estimation are already fully open. The four hard components to replace are **image generation, video generation, music generation, and the coding/orchestration agent**. Lip sync is coupled to the video model.

---

## 2. Component-by-Component Open-Weight Assessment

This section assesses each component. Recommendations reflect the latest (v6) state; superseded picks are noted where they have historical value.

### 2.1 Image Generation

**Current:** Midjourney v8.2 (no character reference; identity lives in a text prompt), GPT Image 2.5/2.6 for identity fixes, Flux.2 Pro for multi-reference consistency.

**Open alternatives (local workhorses):**

| Model | Params | License | VRAM (fp16) | VRAM (int8/quant) | Notes |
|---|---|---|---|---|---|
| **FLUX.1 dev** | 12B | FLUX Non-Commercial 1.0 | ~24 GB | ~14–16 GB | Best open image model; character consistency via IP-Adapter / reference |
| **FLUX.1 schnell** | 12B | FLUX Non-Commercial 1.0 | ~24 GB | ~14–16 GB | Faster, slightly lower quality |
| **SDXL** | 2.6B | OpenRAIL++ | ~8 GB | ~5 GB | Very fast, runs on single A4000 easily |
| **SD 3.5 Large** | 8B | OpenRAIL++ | ~12 GB | ~8 GB | Good quality, runs on single A4000 |
| **PixArt-Σ** | 1.4B | MIT | ~4 GB | ~3 GB | Fast, lower quality |

**Newer stills options (added in later versions):**
- *Qwen-Image 2.1 (local complement, v5):* a 7B single-stream DiT (32 layers, flow matching) with a Qwen3-VL 8B text/condition encoder. Native 2K (2048×2048, presets to 2752×1536); 40 steps default (20–25 community); up to 10 reference images for identity-preserving editing (prefix-KV reuse); native RGBA output (clean cutouts); strong stylized/illustration and in-image text. An 8-step Turbo variant (`Qwen/Qwen-Image-2.1-Turbo`, CFG=1) is ~4–5× faster. In GGUF Q4_K_M it uses ~9.1 GB VRAM (~10.2 GB when editing) — fits one A4000 with headroom. It does **not** replace FLUX.1 dev; it runs in parallel on the other A4000. License: **Qwen Research License (non-commercial only)**.
- *H3-Image (API hero plates, v2 / promoted v4):* open-weight image model (33.1B dense DiT + Qwen3-VL-32B encoder + 2.34 GB VAE, ~135 GB to serve), 4K in under 10 s, up to 16 reference images, 6-step CFG-distilled sampling. It does **not** fit the A4000s (33.1B vs FLUX's 12.3B; best 16 GB fit is a Q4 GGUF DiT + RAM-offloaded 32B encoder — slower and lower quality than FLUX int8) and its community license **excludes US local use**. Use it **via API** for identity-critical hero plates: $0.02–0.08/image, 4K native, up to 16 refs (feed 3–6 refs, prompt expander OFF for identity work). A batch of 50 hero plates at 4K with 3 refs ≈ $2–4.

**Character consistency** (the hardest part):
- **FLUX route (proven workhorse):** IP-Adapter / IP-Adapter FaceID (reference-image conditioning) + a LoRA trained on 20–50 reference images of Claudia's face; InstantID / PhotoMaker for face-specific identity. Most reliable, pixel-stable identity; retrain per character/style change.
- **Qwen-Image 2.1 route:** identity from reference images at inference time (a 2×2 or 3-view character sheet) — works with no LoRA, more flexible for outfits/poses/angles; LoRA training supported (Unsloth bf16 on Ampere — A4000 qualifies).
- **H3-Image route (API):** no LoRA needed — feed 3–6 good Claudia references per request; arguably a stronger zero-training identity path at BF16/INT8 quality, but tuned for photorealism (stylized characters may drift).

**Feasibility on 2× A4000:** ✅ **Very feasible.**
- FLUX.1 dev in int8 fits in one 16 GB A4000 (~14–15 GB); Qwen-Image 2.1 in GGUF Q4_K_M fits the other (~10 GB); the two run in parallel (no shared VRAM).
- SDXL runs comfortably on a single A4000.
- A LoRA trained on Claudia's face can be applied to FLUX.1 (and is trainable for Qwen-Image 2.1).
- Image generation is the easiest component to make fully open.

**Quality gap vs Midjourney:** Moderate. FLUX.1 dev is close to Midjourney v7 quality for photographic stills. The lack of Midjourney's "character reference" feature is compensated by IP-Adapter + LoRA (FLUX) or multi-reference editing (Qwen-Image 2.1 / H3-Image), which is more controllable.

---

### 2.2 Video Generation

**Current:** Seedance 2.5 (primary), Kling, Veo, Wan 3.0 (alternatives). All API-only. Seedance 2.5's unique capability: it copies a reference audio track into its output, which is how Claudia's lip sync works (the video model generates the mouth movement matching the copied audio).

**Open alternative (v1, superseded):** Wan 2.1 1.3B + a separate lip-sync model (LatentSync). This was v1's recommendation and remains the **zero-dollar local fallback** with a known quality gap, but it is superseded by MiniMax H3 (below).

**MiniMax H3 (Ref2VA) — the recommendation (replaces Wan 2.1 + LatentSync):**

**What it is:** a single omni-modal generative model (33B Omni-Transformer + Qwen3-VL-32B text encoder). It unifies text/image/video/audio and generates **video with native stereo audio** in one pass: 4–15 s, 768p (open) or 2K (API), 24 fps, 32 kHz stereo. Released 2026-07-31; open weights on Hugging Face (`MiniMaxAI/MiniMax-H3`, ~5.5M downloads) under a **community license** (not MIT/Apache; commercial use via application).

**Why it matters for Claudia:** H3's **Ref2VA mode** takes a character still + voice/audio clip + optional motion reference and renders that character **singing with natively synced stereo audio**. This is exactly the capability Seedance 2.5 provided via its proprietary audio-copy trick — the "previz performer" role credited in the WHITEPILL film. The launch blog's own example: *"have the character in Image 2 sing, with the vocals matching Audio 3."*

**Local feasibility (v3, corrected):** v2 had judged H3 "API-only, not locally feasible (needs ~4 GPUs)." Verification corrected this: the **pruned INT8 Ref2VA checkpoint (20.97 GB) is real and runs locally** — not by splitting the model across both A4000s (ComfyUI has no native tensor-parallelism for diffusion), but by **offloading to the 80 GB system RAM** on a single 16 GB card. The 80 GB RAM is the key enabler.

Checkpoint sizes (measured):

| Variant | Size |
|---|---|
| BF16 full | 66.28 GB |
| INT8 ConvRot (non-pruned) | 34.04 GB |
| **pruned INT8 ConvRot** | **20.97 GB** |
| pruned W6A8 | 15.98 GB |
| pruned FP8-scaled | 20.96 GB |
| pruned INT4 | ~11.3 GB |
| mixed INT4/INT8 | ~15–16 GB |
| NVFP4 (Blackwell-only) | ~12.5 GB |

Required VAEs (both needed): video VAE 5.21 GB (fp16), audio VAE 0.61 GB (fp32).

**Serving options (verified):** ComfyUI (best overall local; built-in local R2V nodes + HTTP API), Forge Neo (A1111-style, native offloading, tested on 16 GB), SGLang Diffusion / vLLM-Omni (data-center GPUs), h3-ncnn-vulkan (AMD/non-NVIDIA, ~3.5–7 GB), LightX2V (Turbo LoRAs). For this hardware, **ComfyUI** (or Forge Neo) is the practical local path, driven programmatically through its built-in HTTP API (`POST /prompt`, `GET /history`, `/ws`, `/view`, `/upload/image`).

**API cost (the fast/quality route):**

| Tier | $/s (768p) | 100-shot film (~8 s/shot) |
|---|---|---|
| H3-Lite | $0.025–0.04 | $20–32 |
| H3-Highspeed | $0.06 | $48 |
| H3 flagship | $0.08 | $64 |
| H3 flagship 2K | $0.13 | $104 |

First 5 input images per task are free; audio input is free — so feeding Claudia's character stills + vocal stems costs almost nothing extra.

#### H3 on Both A4000s (v6)

v5 ran H3 on a single A4000 (no native tensor-parallelism + a documented multi-GPU reset bug). v6 uses **both** A4000s — verification shows this is a reasonable risk with the right setup: **data-parallel** (two independent instances, 2× concurrent clips, lowest risk) as the default, with **Comfy-H3-MultiStream** (bit-identical, ~1.70× per-clip speedup) as the latency option.

**The reset bug — status and mitigation:** ComfyUI issue #15760 is **still open** (created 2026-08-20, last activity 2026-10-15). It documents reproducible whole-host hard resets (power-cycle, no kernel panic/Xid/AER) when running H3 INT8 ConvRot under multi-GPU concurrency on Linux. A mitigation (kernel 7.1.8 + `iommu=pt` GRUB + NVIDIA driver 615.71.09) dramatically reduced the resets but is **not fully fixed**: ~1 in 5 reboots still enter an unstable state where the first post-reboot H3 run crashes the host; after that first run completes, the host stays stable for hundreds of runs. Hardware in the issue: 2× RTX 5060 Ti 16 GB (80 GB RAM — same as our target), 4× Tesla T4. **No Ampere (A4000) hardware appears**, so A4000 exposure is untested but the bug is H3-INT8 + multi-GPU specific. Takeaway: a known, open, driver/kernel/PCIe/IOMMU interaction; the kernel/driver/IOMMU change is a **risk reduction, not a fix** (~20% residual unstable-boot risk).

**The three custom multi-GPU nodes (verified):** Native ComfyUI does not tensor-parallel the H3 DiT — the speedup comes from custom nodes.

| Node | Repo | Speedup (measured) | Bit-identical? | A4000 fit |
|---|---|---|---|---|
| **Comfy-H3-MultiStream** | `martonsagi/Comfy-H3-MultiStream` | ~1.70× dense (no sparse on A4000); 2.25× with sparse (Ada/Blackwell only) | Yes (MD5 verified) | Best validated; no P2P/NVLink required; Linux-only |
| **H3VM** | `bt420000-collab/ComfyUI-H3-MultiGPU` | ~1.63× E2E (Fast mode, speculative) | No in Fast mode (PSNR ~13 dB); Capacity/Background modes non-speculative | Windows-tested only |
| **buqi-minimax-h3-multigpu** | `buqi-code/buqi-minimax-h3-multigpu` | No published numbers (the "1.95×" claim is unverified) | Yes (Ulysses SP) | Open 16 GB OOM issue; `--highvram` may OOM |

- **Comfy-H3-MultiStream** splits the transformer and VAE across GPUs, keeps weights in pinned RAM, and explicitly requires no peer-to-peer (stages activations through pinned RAM over each card's own PCIe link). Bit-identical. On A4000 (SM86) it runs at the dense ~1.70× because sparse attention requires SM90+ (unavailable on Ampere).
- **H3VM** Fast mode uses speculative execution — faster but not bit-identical. Capacity/Background modes are non-speculative.
- **buqi** Ulysses SP: `world_size` must divide 56 heads (2 is valid), bit-identical, but has an open OOM issue on 16 GB cards and no published speedup.

**A4000 (Ampere) specifics:** No sparse attention (SM86 < SM90) → MultiStream capped at ~1.70× dense (not 2.25×). No FP8 (SM86) → INT8 ConvRot works, but FP8 paths unavailable. PCIe 4.0 x16 (no NVLink) — wider than the 5060 Ti test (Gen3 x8); the SP all-to-all is the bottleneck but PCIe-only is fine. No Ampere validation exists for any of the three nodes — all speedup numbers are from Ada/Blackwell/Hopper; A4000 absolute times will be slower. Power: two A4000s = ~600 W GPU load — ensure PSU headroom.

**Other multi-GPU paths (verified):** vLLM-Omni DLO TP2 is **not feasible** (needs 200+ GiB host RAM; you have 80 GB). SGLang Ulysses SP2 works in principle (56/2 = 28 heads/rank) but is validated only on data-center GPUs; not the practical path here.

**Launch flags (verified in ComfyUI source):** All four are real: `--cuda-device all` (or `0,1`), `--disable-dynamic-vram`, `--disable-pinned-memory`, `--highvram`. **Critical correction: do NOT use `--disable-dynamic-vram` on 16 GB cards** — the ~20 GB DiT needs VRAM streaming and will OOM without it. Use `--cuda-device all` and let dynamic VRAM stream the model. Add `--highvram` only if the SP node requires it (buqi does).

**Recommended multi-GPU strategy:**

*Option A — Data-Parallel (safest, recommended first):*
```bash
CUDA_VISIBLE_DEVICES=0 python main.py --port 8188   # instance 1
CUDA_VISIBLE_DEVICES=1 python main.py --port 8189   # instance 2
```
Two independent ComfyUI instances, one per GPU. No SP/NCCL, no multi-GPU concurrency trigger. **2× concurrent clip throughput** (2 clips at once, not 1 clip faster). Each GPU streams the ~20 GB DiT via dynamic VRAM. **Avoid `--use-sage-attention` and `--use-ck-attention`** (correlated with the #15760 crashes). Risk: low — the exact setup ibeuel used in the issue (2× 5060 Ti, 80 GB RAM, two instances, "both work normally without errors").

*Option B — Comfy-H3-MultiStream (best validated speedup, bit-identical):* Transformer + VAE split, pinned-RAM weight cache, no P2P required. Bit-identical. ~1.70× dense on A4000. 80 GB RAM is sufficient (~20 GB DiT + ~13 GB encoder ≈ 33 GB cached in pinned RAM). Risk: moderate (Linux-only, no Ampere validation, PCIe exchange is the bottleneck). Use when single-clip latency matters (e.g., iterating on one hero clip).

*System-level mitigations (regardless of option):* (1) Kernel 7.1.8 + `iommu=pt` + NVIDIA driver 615.71.09 — reduces (does not eliminate) the #15760 risk. (2) Avoid `--use-sage-attention` / `--use-ck-attention` for data-parallel. (3) Monitor power/temps (600 W GPU load). (4) Test the first run after each reboot carefully (highest-risk moment). (5) Do NOT use `--disable-dynamic-vram` on 16 GB cards.

**Local vs API for video — the honest trade-off:**

| | Local (2× A4000 + 80 GB RAM) | API (MiniMax platform) |
|---|---|---|
| Cost per 100-shot film | **$0** | $20–104 (Lite → flagship 2K) |
| Speed | data-parallel: 2 clips at once; MultiStream: ~1.70× per clip; single-card baseline ~20+ min/clip | minutes |
| Quality | INT8 (very close to BF16); MultiStream bit-identical | BF16 (reference) |
| Privacy | fully local | cloud |
| Risk | #15760 reset bug (mitigated, ~1/5 residual); no Ampere validation | pricing/availability changes |
| 2K / Context-IR | **not available locally** (API-only) | available |

**Verdict:** local H3 on both A4000s is now a real, faster $0 option — data-parallel doubles throughput, MultiStream cuts single-clip time ~1.70×. It is still slower than the API and carries a (mitigated) reset-bug risk, so the pragmatic pipeline remains a **hybrid**: API for fast/quality/2K production, local (both GPUs) for $0/offline/privacy/high-throughput batch renders.

**Zero-cost local fallbacks (if H3 is unavailable):**
- Wan 2.1 1.3B (single A4000, lower quality) + a separate lip-sync model
- Wan 2.1 14B (best open video model; needs both A4000s or aggressive quantization)
- CogVideoX-5B (5B, MIT, ~12 GB fp16, 6 s @ 8 fps)
- CogVideoX-2B (2B, MIT, ~8 GB, 6 s @ 8 fps)
- Open-Sora 2.0 (11B, Apache 2.0, ~22 GB fp16, 6 s @ 24 fps)
- Mochi 1 (10B, MIT, ~20 GB, 5 s @ 30 fps)
- LTX-Video (2B, iMatics, ~6 GB, 5 s @ 24 fps)
- HunyuanVideo (13B, Tencent Custom, ~24 GB, 5 s @ 24 fps — restrictive license)

**Lip-sync post-processing options (if H3 Ref2VA is unavailable):**

| Lip-sync Model | Params | License | VRAM | Notes |
|---|---|---|---|---|
| **LatentSync** | ~1B | Apache 2.0 | ~4 GB | Best open lip sync; syncs face to audio |
| **EchoMimic** | ~3B | Apache 2.0 | ~6 GB | Good quality; talking head |
| **SadTalker** | ~1B | MIT | ~4 GB | Simple; lower quality |
| **Wav2Lip** | ~0.5B | MIT | ~2 GB | Fast; lower quality |
| **MuseTalk** | ~1B | Apache 2.0 | ~4 GB | Real-time capable |

Pipeline for open lip sync (fallback): (1) generate a video clip of Claudia (open video model), (2) apply a lip-sync model to align the mouth to the song's vocal stem, (3) result is a "sung clip" with measured sync. H3 Ref2VA replaces this two-stage hack with one native generation.

**Feasibility on 2× A4000:** ✅ **Feasible (local, slow) / ✅ (API, fast).**
- Local: H3 pruned INT8 (20.97 GB) on a single A4000 with ~5 GB offloaded to RAM, or both A4000s (data-parallel / MultiStream). Expect ~20+ min per 15 s clip single-card; data-parallel doubles throughput; MultiStream ~1.70× per clip. A 100-shot film is ~30+ hours single-card.
- API: minutes per clip, BF16 quality, only route to 2K / smart-context.
- Video generation was the **bottleneck** of the entire pipeline in v1; H3 closes the quality gap, with the API as the fast path and local (both GPUs) as the $0 high-throughput path.

**Quality gap vs Seedance 2.5:** Closed for the singing-performer role (H3 Ref2VA does what Seedance's audio-copy trick did). H3 clips cap at 15 s (Seedance 2.5 goes to 30–90 s), and the community license is less permissive than Apache 2.0. Open fallback models (Wan 2.1 1.3B, CogVideoX) still produce shorter, less coherent clips with more artifacts — the 90–140 shots per film multiply the per-clip gap and mean ~2–4× more re-rolls per shot.

---

### 2.3 Music / Song Generation

**Current:** Suno v6 (full songs with lyrics, style, structure), Lyria (quick tier).

**Open alternative (v1, superseded):** MusicGen 3B (CC-BY-NC 4.0, "very large quality gap"). This was v1's recommendation; it is superseded by YuE2 (below) but remains a zero-cost local option. (Seed-Music is not open.)

**YuE2-3B — the recommendation (replaces MusicGen 3B):**

**What it is:** ~3.58B AR–NAR Mixture-of-Transformers from the m-a-p team (HKUST, Tokenwave, NYU, Stanford, MBZUAI, NOIZ, ACE Studio). Released late Sept 2026 (arXiv:2609.33757). It writes an **editable melody-and-chord score (ABC notation)** first, then renders it into a full 48 kHz stereo song — vocals and accompaniment.

| Property | Value |
|---|---|
| Max song length | ~5 minutes (full songs) |
| Vocals | Yes — full songs with singing, plus instrumental mode |
| VRAM | ~11.2 GiB peak (full CoT); ~14 GiB at max context |
| Speed | ~71 s per 3.6-min song on an RTX 4090 |
| License | Weights: CC BY-NC 4.0 **with explicit creator permission** (individuals/creators may monetize outputs); code: Apache 2.0; commercial product embedding needs a license |
| Runs on 2× A4000? | **Yes** — 11–14 GiB fits in a single 16 GB A4000 (tight at max context; fine at normal song lengths) |

**Quality:** On WildSongBench (192 prompts), YuE2 standard scores **6.73** vs **Suno v6 at 6.56** and Suno v5 at 6.87 (YuE2 best-of-8: 6.96). It is far ahead of MusicGen 3B (a 2023-era model not even in the comparison set). Expert blind listening favors it over separate LM+diffusion baselines.

**Bonus for the Claudia pipeline:** the editable symbolic score means the LLM orchestrator (Qwen4) can **revise the composition** — change a chord, fix a melodic phrase, adjust structure — and re-render, instead of re-rolling the whole song. A new capability v1 didn't have.

**vs v1 recommendation (MusicGen 3B):** decisive upgrade. v1 called music the "very large quality gap" and recommended paying Suno $10–30 per song. YuE2 removes that: local, free, benchmark-beating, and agentic-editable.

**Caveat:** CC BY-NC weights — fine for an individual creator monetizing Claudia's songs (explicitly permitted); a commercial product bundling YuE2 needs a license.

**Short-clip open music options (sub-song / bed material):** Stable Audio Open (1B, OpenRAIL++, ~47 s), AudioLDM 2 (1B, CC-BY-NC, ~10 s), Riffusion (~1B, MIT, ~30 s), YuE 1B (Apache 2.0, ~30 s — YuE2's predecessor).

**Feasibility on 2× A4000:** ✅ **Feasible.** YuE2-3B runs on a single A4000 (11–14 GiB). The quality gap vs Suno v6 is now closed (YuE2 beats it on WildSongBench).

**Quality gap vs Suno v6:** Closed — YuE2 standard (6.73) beats Suno v6 (6.56) on WildSongBench. For a "Claudia" music video where the song is the centerpiece, this is the component v1 found hardest; v2's YuE2 resolves it locally.

---

### 2.4 Coding Agent / Orchestration

**Current:** Claude Code (Opus 5.5 / Fable 5.2) as the production agent — writes lyrics, storyboards, prompts, edit decisions, and motion design code. Codex as alternative.

**Open alternative (v1, superseded):** Qwen 2.5 14B (v1's pick). The v1 table also listed Llama 3.1 70B/8B, Qwen2.5 72B/32B, DeepSeek-V3, Mistral Small 3, and Gemma 2 27B — all superseded by Qwen4, most of them too large for 2× A4000. Superseded by Qwen4-35B-A3B (below).

**Qwen4-35B-A3B — the recommendation (replaces Qwen 2.5 14B):**

| Model | Params | License | Context | VRAM (INT4) | Fit on 2× A4000 + 80 GB |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (Dec 2026) | ~56B total, **3.8B active** (MoE) | Apache 2.0 | **1M native** | ~22 GB + PLE (20.5B) offloaded to RAM | ✅ **Best fit** |
| **Qwen3.8-27B** (Aug 2026) | 27B dense, multimodal | Apache 2.0 | 262K → 1M (YaRN) | ~14–16 GB | ✅ Fits one card |
| Qwen 2.5 14B (v1 pick, 2024) | 14.7B dense, text-only | Apache 2.0 | 128K | ~8 GB | ✅ Easy, but weakest |

**Why Qwen4-35B-A3B is the top pick:**
1. **Speed:** only ~3.8B params active per token → ~100 tok/s at 38K context (community reports), despite ~56B total. The dense 27B is slower.
2. **Context:** 1M tokens native — the whole film's storyboard, EDL, and prompt history fits in one context.
3. **Agentic benchmarks:** DeepSWE v1.1 61.8, AutomationBench-AA 57.9 — competitive with much larger models; both ahead of Qwen 2.5 14B by a wide margin.
4. **Multimodal:** native image+video input — the agent can look at generated stills/clips and critique them.
5. **Hardware match:** INT4 GGUF ~22 GB in 32 GB VRAM; the 20.5B n-gram (PLE) table offloads to the 80 GB RAM — exactly the design this machine is good at.
6. **License:** Apache 2.0.

**Qwen3.8-27B** is the runner-up: stronger raw per-task coding scores (SWE-bench Pro 61.7, Terminal Bench 2.1 73.0, OSWorld 84.3) but dense/slower, 262K default context, and FP8 (~28 GB) is tight.

**vs v1 recommendation (Qwen 2.5 14B):** two generations ahead. Qwen4-35B-A3B is a clear upgrade in capability, context, speed, and modality while still fitting the hardware.

**The orchestration problem:** The Claudia pipeline uses the LLM as a **creative director**: writing lyrics, designing storyboards, crafting image/video prompts, making edit decisions, and writing motion design code. This requires a model with strong creative writing, code generation, and long-context reasoning.

**Practical approach:**
- **Qwen4-35B-A3B (INT4)** on the A4000s: capable for prompt writing, storyboard planning, code generation, and (with 1M context) managing the whole film in one context.
- **8 GB remote box:** Qwen 3.5 9B (Q4_K_M) as an always-on triage/captioning LLM (see §3.3) — runs in parallel while Qwen4 does agentic work.
- **CPU inference:** 80 GB RAM can run a 70B model in int4 on CPU, but at ~5–10 tokens/sec it's too slow for interactive use.

**Feasibility on 2× A4000:** ✅ **Feasible.** Qwen4-35B-A3B INT4 (~22 GB) + PLE offloaded to RAM fits comfortably; it is less VRAM-hungry than video generation and can share the GPU with other tasks if scheduled carefully.

**Quality gap vs Claude Opus:** Moderate for creative tasks (lyrics, storyboard design); smaller for mechanical tasks (prompt formatting, EDL management, code generation). Qwen4's 1M context + multimodal input narrows the gap for film-wide orchestration.

---

### 2.5 Components Already Fully Open

These require **no changes**:

| Component | Tool | License |
|---|---|---|
| Stem separation | demucs (htdemucs) | MIT |
| Forced alignment | wav2vec2 CTC + Viterbi | CC-BY-4.0 |
| Beat map / onset detection | librosa | ISC |
| Depth estimation | Depth-Anything-V2-Small | Apache 2.0 |
| Render engine | JavaScript + headless Chromium | MIT / Apache 2.0 |
| Video encoding | ffmpeg | LGPL |
| 3D rendering | Blender | GPL |
| Mesh generation | TripoSG | Apache 2.0 |
| Head mattes | SAM2 | Apache 2.0 |
| Word verification | faster-whisper | MIT |
| Lip measurement | MediaPipe | Apache 2.0 |

Audio analysis, depth estimation, and the render engine are unchanged from v1 — all already open.

---

## 3. Hardware Budget: 2× A4000 (16 GB each) + 80 GB RAM + 8 GB Remote GPU

### 3.1 VRAM Allocation Strategy

Since the A4000s have no NVLink, each GPU is an independent 16 GB pool. The strategy is to **time-mux** workloads across the two GPUs (and to run the 8 GB box in parallel on its own machine):

| Phase | GPU 1 (16 GB) | GPU 2 (16 GB) | 8 GB remote |
|---|---|---|---|
| **Image generation** | FLUX.1 dev (int8, ~14 GB) | Qwen-Image 2.1 (GGUF Q4_K_M, ~10 GB) | SDXL drafts (tight, optional) |
| **Video generation** | H3 Ref2VA (pruned INT8, ~20 GB, RAM-offloaded) — data-parallel instance 1 | H3 Ref2VA — data-parallel instance 2 (or MultiStream SP) | — |
| **Music generation** | YuE2-3B (fp16, ~11–14 GB) | — | — |
| **LLM orchestration** | Qwen4-35B-A3B (INT4, ~22 GB + PLE→RAM) | — | Qwen 3.5 9B (Q4_K_M, ~7.6 GB) triage/captioning |
| **Audio analysis** | — | — | demucs + wav2vec2 + faster-whisper + librosa (~0.5–7 GB) |
| **Depth estimation** | — | — | Depth-Anything-V2-Small (~2–3 GB) |
| **Render** | CPU (Chromium + ffmpeg) | CPU | — |

**Key constraint:** You cannot run a 20 GB video model and a 22 GB LLM simultaneously on the same GPU. The workflow is **sequential per GPU** for the heavy local models:
1. Generate all images (GPU 1: FLUX.1, GPU 2: Qwen-Image 2.1, in parallel)
2. Generate all video clips (both A4000s: H3 data-parallel, or MultiStream)
3. Generate music (GPU 1: YuE2)
4. Run LLM for orchestration (GPU 1: Qwen4; 8 GB box: Qwen 3.5 9B in parallel)
5. Audio analysis + depth (8 GB remote, in parallel with 1–4)
6. Render (CPU)

### 3.2 RAM Usage

| Component | RAM |
|---|---|
| OS + system | ~4 GB |
| Chromium render engine | ~2–4 GB |
| H3 DiT + encoder offload (pinned) | ~20–33 GB |
| Audio analysis (demucs, wav2vec2) | ~4–8 GB (mostly on the 8 GB box) |
| LLM (Qwen4 PLE table + CPU-offloaded layers) | ~20–40 GB |
| Video frame buffers | ~4–8 GB |
| **Total (worst-case sum)** | **~54–88 GB; components are mostly phase-separated, so 80 GB is sufficient** |

80 GB RAM is sufficient for all components — it is the key enabler for H3 local (RAM offload) and Qwen4 (PLE offload).

### 3.3 The 8 GB Remote GPU (new, v3 + v4)

Because the 8 GB GPU is on a **separate machine**, it never competes for local VRAM — it can run an **independent task in parallel** with everything the A4000s are doing. The winning pattern is **one dedicated single-purpose server per 8 GB box**, dispatched over a job relay.

| Rank | Role | Model(s) | VRAM on 8 GB | Verdict |
|---|---|---|---|---|
| 1 | **Audio-analysis server** | demucs, wav2vec2, faster-whisper, librosa | ~0.5–7 GB (demucs tightest) | **FITS** (demucs tight) |
| 2 | **Depth-map server** | Depth-Anything-V2-Small | ~2–3 GB | **FITS** (easy) |
| 3 | **Draft-image + LoRA server** | SDXL (+ light LoRA) | ~7–8 GB | **FITS** (tight) |
| 4 | **Triage / captioning LLM** | **Qwen 3.5 9B (Q4_K_M)** (14B INT4 = tight) | ~7.6 GB (9B) | **FITS** (9B) |
| 5 | **Draft-video server** | Wan 2.1 1.3B (GGUF/WanGP) | ~4–6 GB (GGUF) / ~8 GB (FP16) | **FITS** (GGUF) / tight (FP16) |
| — | FLUX.1 dev int8 stills | FLUX.1 dev int8 | ~13–14 GB | **NO** — stays local |

**Highest-value use:** an **audio-analysis server** (demucs + wav2vec2 + faster-whisper + librosa). All fit 8 GB (demucs is the tight one — chunk long tracks), and it runs fully in parallel while YuE2 renders music and FLUX renders stills locally. This removes the entire local audio-analysis phase from the A4000 time-mux.

**The 8 GB LLM — Qwen 3.5 9B (v4, replaces Qwen 2.5 7B):**
- **Exact HF repo: `Qwen/Qwen3.5-9B`** (4.78M downloads, Apache 2.0). 9,653,100,528 params (dense, not MoE), 32 layers, hidden 4096, vocab 248,320.
- **Hybrid Gated-DeltaNet attention:** 8 of 32 layers are full attention, 24 are linear-attention with a fixed-size recurrent state — KV cache is tiny (~16 KB/token → 32K context ≈ 512 MB).
- **Multimodal (early fusion): native image AND video input** — the headline difference vs Qwen 2.5 7B (text-only). Great for captioning frames/clips.
- **262,144 native context**, extensible to ~1,010,000. 1 MTP layer.
- **VRAM fit:** Q4_K_M (GGUF) ~5.7 GB; with ~0.9 GB vision projector + ~0.5 GB KV (32K) + overhead ≈ **~7.6 GB** → fits 8 GB even with vision at 32K context. **Cap context at ~32K** on this box.
- **Quality vs Qwen 2.5 7B / 14B:** a generation jump (MMLU-Pro 82.5, GPQA 81.7, IFEval 91.5, LiveCodeBench 65.6, BFCL-V4 66.1, VideoMME 84.5) — beats Qwen 2.5 14B by wide margins while smaller, faster, and multimodal.
- **Runtime:** Ollama `qwen3.5:9b` recommended (zero-friction REST API); llama.cpp with **pre-converted GGUFs** (HF→GGUF hybrid-layout bug #27019, fixed Sep 2026 — don't self-convert unless on recent master); vLLM not viable on 8 GB (FP8 weights alone are 9.7 GB).

**What it is NOT good for:** anything needing >8 GB resident — FLUX.1 dev int8 (13–14 GB) and the big video/LLM models stay local.

---

## 4. Feasibility Summary

| Component | Open-Weight Feasible? | Quality Gap | Difficulty |
|---|---|---|---|
| Image generation | ✅ Yes (FLUX.1 + LoRA; Qwen-Image 2.1; H3-Image API) | Moderate | Low |
| Video generation | ✅ Yes (H3 local slow / API fast) | Closed (H3); large (fallbacks) | High |
| Lip sync | ✅ Yes (H3 Ref2VA native; LatentSync fallback) | Closed (H3) | Medium |
| Music generation | ✅ Yes (YuE2, beats Suno v6) | Closed | Medium |
| Audio analysis | ✅ Yes (already open; 8 GB remote) | None | None |
| Depth estimation | ✅ Yes (already open; 8 GB remote) | None | None |
| Render engine | ✅ Yes (already open) | None | None |
| LLM orchestration | ✅ Yes (Qwen4-35B-A3B; Qwen 3.5 9B 8 GB) | Moderate (creative) | Medium |
| Character consistency | ✅ Yes (FLUX LoRA + IP-Adapter; Qwen-2.1 refs; H3-Image 16-ref) | Moderate | Medium |

### Overall Verdict

**A fully local, fully open-weight pipeline is now genuinely possible.** Music (YuE2), stills (FLUX.1 + LoRA, Qwen-Image 2.1), LLM (Qwen4-35B-A3B), and video (H3 Ref2VA on both A4000s, offloaded to the 80 GB RAM) all run on the local hardware. The 8 GB remote GPU absorbs the small parallel workloads (audio, depth, drafts, triage).

The remaining trade-offs:
1. **Video is the one slow local step.** H3 local is free but slow (single-card ~20+ min/clip; data-parallel doubles throughput; MultiStream ~1.70× per clip). The pragmatic pipeline is a **hybrid**: API for fast/quality/2K production, local (both GPUs) for $0/offline/privacy/high-throughput batch renders.
2. **The 8 GB remote GPU is a force multiplier, not a bottleneck.** Because it's on a separate machine, it runs in parallel and frees the A4000s for the heavy local models.
3. **Two real caveats:** (a) H3 local has a US license caveat and a multi-GPU reset bug (#15760, mitigated to ~1/5 residual unstable boots) — use data-parallel first; (b) 2K and smart-context (Context-IR) remain API-only.
4. **Porting is de-risked** by the existing `claudia-bot` repo (see §8) — the "write the pipeline" work is mostly "add one provider module + wire the models block."

The render engine, audio analysis, and post-production pipeline are already fully open and require no changes. The kinetic typography, 2.5D parallax, beat-locked cuts, and broadcast encoding all work identically with open-generated assets.

---

## 5. What Would Need to Be Built

The v1 build plan (with effort estimates, preserved in §10) is now substantially de-risked by the existing `claudia-bot` repo, which provides a working, tested reference implementation of the whole pipeline (see §8). The remaining work:

1. **Character LoRA**: Train a LoRA on 30–50 reference images of Claudia's face for FLUX.1 (and optionally for Qwen-Image 2.1, whose reference-image workflow may need no LoRA). (1–2 days)

2. **Local video provider**: Wrap H3 Ref2VA (ComfyUI HTTP API) with the same interface as the current `slop gen` module; add the H3 GPU profile and a time/VRAM gate in place of the spend gate. (1–2 weeks)

3. **Local stills provider**: Wire FLUX.1 dev int8 + LoRA (primary) and Qwen-Image 2.1 GGUF Q4_K_M (complement) into the local provider. (days)

4. **Local music provider**: Wrap YuE2-3B with a lyrics-to-song interface (editable ABC score + re-render loop). (1 week)

5. **Local LLM**: Qwen4-35B-A3B (INT4, PLE→RAM) for orchestration; Qwen 3.5 9B (Q4_K_M, Ollama) on the 8 GB box for triage/captioning. (1 week)

6. **GPU scheduling**: Implement a job scheduler that time-muxes the heavy local models across the two A4000s and dispatches the 8 GB box in parallel. (1 week)

7. **Quality compensation**: Increase re-roll budget for video clips, add manual selection steps, and accept longer production times for local renders.

---

## 6. Estimated Production Time & Cost

| Metric | Current (API) | Open-Weight (2× A4000 + 8 GB remote) |
|---|---|---|
| Quick tier (1 sitting) | ~37 min compute, $0–20 | ~4–6 hours compute, $0 (electricity) |
| Studio tier | 1–2 days, $50–110 | 5–10 days, $0 (electricity) |
| Director tier | 19–41 hours, $90–350 | 3–5 weeks, $0 (electricity) |
| Per-clip generation (video) | ~2–5 min (API) | ~15–45 min (local GPU); data-parallel: 2 clips at once |
| Per-image generation | ~10–30 s (API) | ~30–90 s (local GPU) |
| Per-song generation | ~2–5 min (API) | ~10–30 min (local GPU; YuE2 ~71 s per 3.6-min song on a 4090) |

**Note:** The open-weight approach trades money for time. A film that costs $100 in API fees might take 3–5 weeks of GPU time on the A4000s. With H3 on both A4000s (data-parallel), local video throughput roughly doubles vs single-card, but it is still slower than the API. The quality trade-off is now closed for music and (via H3) video; the remaining cost is time.

---

## 7. Recommended Hybrid Approach (Pragmatic)

If the goal is **maximum quality with minimum API spend**, the best hybrid (reflecting the v6 state) is:

| Component | Approach | Cost |
|---|---|---|
| Image generation (local) | **FLUX.1 dev int8 + LoRA** (primary); **Qwen-Image 2.1 GGUF Q4_K_M** (complement) | $0 |
| Image generation (hero plates) | **H3-Image API** (16 refs, 4K) or cheaper **Qwen-Image 2.1 API** ($0.016–0.04) | $2–4 per 50 plates |
| Video generation (bulk) | **H3 API** (fast, BF16, 2K) | $20–104 per film |
| Video generation ($0 / offline / batch) | **H3 local on both A4000s** (data-parallel / MultiStream) | $0 |
| Lip sync | **H3 Ref2VA native** (local or API) | $0 (local) |
| Music generation | **YuE2-3B** (local) | $0 |
| Audio analysis | **demucs + wav2vec2 + faster-whisper** (8 GB remote) | $0 |
| Depth estimation | **Depth-Anything-V2-Small** (8 GB remote) | $0 |
| Render engine | **JavaScript + Chromium** (local) | $0 |
| LLM orchestration | **Qwen4-35B-A3B** (local) + **Qwen 3.5 9B** (8 GB triage) | $0 |
| **Total** | | **$0 (fully local) to ~$108 (all-API video + hero plates) per film** |

This hybrid keeps the most quality-critical, time-sensitive component (video) on the best available model via API when speed/2K matters, while making everything else fully local. The fully-local variant ($0) is now genuinely viable thanks to YuE2 (music), H3 on both A4000s (video), and Qwen4 (orchestration).

---

## 8. Porting the claudia-bot Repo to Local Open Models (v6.1)

The original `claudia-bot` repo (cloned to `claudia-bot/`, branch `Local-Claudia`, v0.3.7, MIT) is a working, tested reference implementation of the whole pipeline — Python CLI (`slop`), a JS/Chromium render engine, a GPU relay, the audio pipeline, and the data contracts. **It is the single most useful asset in the project and the porting skeleton.** Full analysis: `docs/initial-research/repo_claudia_bot_local_port.md`.

**Key findings:**
- **The data contracts are provider-agnostic** (`beats.json`, `words.json`, `hits.json`, `shots.json`, `clips/<id>.json`, `edl.json`). The port reuses them as-is; only `clips/<id>.json` (a `provider` field) and `project.json`'s `models` block change.
- **The provider abstraction is the porting seam.** Generation is split into provider clients (`openrouter.py`, `video.py`, `images.py`, `song.py`) with a submit-then-poll shape and a `--provider` CLI choice (`openrouter`, `higgsfield`). **ComfyUI's HTTP API is the same pattern** (`POST /prompt` → poll `GET /history` → download), so the local provider is a thin new client, not a rewrite.
- **H3 Ref2VA maps 1:1 onto the existing sung-clip flow** (image ref + audio ref → native lip sync, no first-frame mode). The repo's `avsync` lip-sync check (NCC + log-mel, divergence point, cut at the last eighth before divergence) works directly on H3 takes.
- **Ports directly (no new code):** the audio pipeline (htdemucs/wav2vec2/whisper — exactly the 8 GB remote audio server), the render engine, `avsync`, the GPU relay (a working two-machine relay), board/EDL/review/taste, and jobs/ledger/gates.
- **Must be added:** a `local`/`comfyui` provider (H3 video, FLUX.1/Qwen-Image 2.1 stills, YuE2 music), a local LLM (Qwen4-35B-A3B / Qwen 3.5 9B via Ollama), an H3 GPU profile, and a time/VRAM gate in place of the spend gate.
- **Stays API/cloud:** Midjourney, Suno, Grok Imagine/Higgsfield/OpenRouter (kept as the fast/2K hero-plate path and fallback), and the Grok-Bot template mechanics (prime-agent is the directing brain instead).

**Impact on the analysis:** this substantially de-risks the local pipeline. The "write the pipeline" work is mostly "add one provider module + wire the models block," reusing the repo's tested audio, render, sync, and relay code. The `Local-Claudia` branch is the clean working branch for the port (add the local provider alongside the existing API providers; keep the mocked test suite as the safety net).

---

## 9. License Notes

| Model | License | Practical implication |
|---|---|---|
| YuE2-3B | CC BY-NC 4.0 + creator permission | Individuals/creators may monetize outputs; product embedding needs a license |
| MiniMax H3 / H3-Image | MiniMax community license | Open weights; **US local-use caveat** (H3-Image also excludes EU/UK/KR); API use is cleaner |
| FLUX.1 dev | FLUX Non-Commercial 1.0 | Non-commercial free; commercial license available |
| Qwen-Image 2.1 / Turbo / PE | Qwen Research License | **Non-commercial only**; commercial use needs a separate Qwen license |
| Qwen-Image / Qwen-Image-Edit (20B, older) | Apache 2.0 | Permissive, but 20B (~50 GB) doesn't fit 16 GB |
| Qwen4-35B-A3B / Qwen3.8-27B / Qwen 3.5 9B / Qwen 2.5 7B | Apache 2.0 | Fully permissive |
| Wan 2.1, LatentSync, MusicGen | Apache 2.0 / MIT / CC-BY-NC | As in v1 |

For a US-based creator, the **API route is the license-clean path** for H3 video, H3-Image, and Qwen-Image-2.1. Local H3/H3-Image/Qwen-Image-2.1 use should be confirmed against the current license terms (US coverage / commercial use) before relying on it. All other components are permissive or creator-friendly.

---

## 10. Reference: details from earlier versions

Consolidated from the "Carried-forward reference" sections of v1–v5. These details were dropped from the main body along the way but are still useful; none are obsolete (superseded recommendations are marked as such).

**From v1** (full open-weight baseline; its model picks were later replaced, but the reference material below stands):
- Zero-cost local video fallbacks: CogVideoX-5B (5B, MIT, ~12 GB, 6 s @ 8 fps), CogVideoX-2B, Open-Sora 2.0 (11B, Apache 2.0, ~22 GB), Mochi 1 (10B, MIT, ~20 GB), LTX-Video (2B, ~6 GB).
- Lip-sync post-processing options if H3 is unavailable: EchoMimic (~3B, ~6 GB), SadTalker (~1B, MIT), Wav2Lip (~0.5B), MuseTalk (~1B, real-time).
- Short-clip open music: Stable Audio Open (1B, ~47 s), AudioLDM 2 (1B), Riffusion (~1B, MIT), YuE 1B (Apache 2.0 — YuE2's predecessor).
- CPU inference rule of thumb: 70B int4 on 80 GB CPU ≈ 5–10 tok/s, too slow for interactive use.
- Build effort estimates: character LoRA 1–2 days; video pipeline + lip-sync 1–2 weeks; music pipeline 1 week; LLM orchestration 1 week; GPU time-mux scheduler 1 week.
- Production time/cost baseline: studio tier 1–2 days/$50–110 (API) vs 5–10 days local; per-clip ~2–5 min API vs ~15–45 min local; open video means ~2–4× more re-rolls per shot.

**From v2** (YuE2 / H3 / Qwen4 introduction):
- YuE2: ~71 s per 3.6-min song on RTX 4090; WildSongBench (192 prompts) YuE2 standard 6.73 vs Suno v6 6.56, Suno v5 6.87 (best-of-8 6.96); editable ABC score lets the orchestrator revise and re-render instead of re-rolling.
- H3 API: first 5 input images per task free, audio input free; clips cap at 15 s (vs Seedance 2.5's 30–90 s); H3-Image API $3.80 per million tokens.
- Qwen4-35B-A3B: ~56B total / 3.8B active MoE, 1M native context, ~100 tok/s at 38K; INT4 GGUF ~22 GB with the 20.5B PLE n-gram table offloaded to RAM; DeepSWE v1.1 61.8, AutomationBench-AA 57.9. Runner-up Qwen3.8-27B: SWE-bench Pro 61.7, Terminal Bench 2.1 73.0, OSWorld 84.3.

**From v3** (H3 local verification + 8 GB remote GPU):
- H3 checkpoint sizes: BF16 66.28 GB; INT8 ConvRot 34.04 GB; pruned INT8 20.97 GB; pruned W6A8 15.98 GB; pruned FP8-scaled 20.96 GB; pruned INT4 ~11.3 GB; mixed INT4/INT8 ~15–16 GB; NVFP4 ~12.5 GB. Required VAEs: video 5.21 GB (fp16) + audio 0.61 GB (fp32).
- ComfyUI driving surface: `POST /prompt`, `GET /history`, `/ws`, `/view`, `/upload/image`. Serving options: Forge Neo, SGLang Diffusion / vLLM-Omni (data-center), h3-ncnn-vulkan (AMD, ~3.5–7 GB), LightX2V (Turbo).
- Single-card baseline: ~20+ min per 15 s clip on a 16 GB card, ~30+ h per 100-shot film (24 GB 3090 reference: 23 min 17 s, peak ~19.8 GB). INT8 is "very close" to BF16, not lossless (~8% accuracy cost cited).
- `--disable-pinned-memory` rationale: default pinned memory can eat ~30 GB host RAM and OOM.
- 8 GB remote GPU role ranking: audio-analysis server (demucs/wav2vec2/faster-whisper/librosa, ~0.5–7 GB, demucs tightest) highest value; depth-map server (~2–3 GB); SDXL draft-image (~7–8 GB, tight); Wan 2.1 1.3B GGUF draft-video (~4–6 GB); FLUX.1 dev int8 (13–14 GB) does NOT fit.

**From v4** (Qwen 3.5 9B + H3-Image detail):
- Qwen 3.5 9B: 9,653,100,528 params, 32 layers, hybrid Gated-DeltaNet (8 full-attention layers), 262,144 native context, native image+video; Q4_K_M ~5.7 GB + 0.9 GB vision + ~0.5 GB KV ≈ 7.6 GB; cap context ~32K; MMLU-Pro 82.5, GPQA 81.7, IFEval 91.5, LiveCodeBench 65.6, BFCL-V4 66.1, VideoMME 84.5. Run via Ollama `qwen3.5:9b` or pre-converted GGUFs (HF→GGUF hybrid-layout bug #27019, fixed Sep 2026); vLLM not viable on 8 GB.
- H3-Image: 33.1B DiT + Qwen3-VL-32B encoder (66.7 GB BF16) + 2.34 GB VAE, ~135 GB to serve; 6-step CFG-distilled, native 4K in <10 s, up to 16 refs; unsloth DiT quants Q2_K 7.75 GB (LPIPS 0.44) → Q8_0 22.03 GB (0.083); API 1K $0.022 / 2K $0.023 / 4K $0.069, 3-ref 4K edit $0.079 (~$2–4 per 50 plates); tuned for photorealism (stylized characters may drift); prompt expander OFF for identity work.

**From v5** (Qwen-Image 2.1 detail):
- Qwen-Image 2.1: 7B DiT + Qwen3-VL 8B encoder; native 2K, 40 steps (20–25 community), up to 10 refs, native RGBA, 8-step Turbo ~4–5× faster; GGUF Q4_K_M ~9.1 GB VRAM (~10.2 GB editing); INT8/FP8 ~17 GB needs CPU offload; ~1–3 min per 1024² on A4000; reference-image identity (3-view sheet) works with no LoRA; Unsloth bf16 LoRA training works on Ampere; API pro $0.04 / turbo $0.016 per image, 10 free images; Qwen Research License (2026-09-20) non-commercial only, commercial contact model-business@notice.qwencloud.com; older 20B Qwen-Image / -Edit are Apache 2.0 but ~50 GB (don't fit 16 GB).

---

## 11. Document history

This document consolidates six successive analyses (2026-12-08 → 2026-12-10):

- **v1** (`analysis_open_weight_claudia.md`, 2026-12-08): initial baseline — full open-weight assessment of the Claudia pipeline; recommends FLUX.1/SDXL for stills, Wan 2.1 + LatentSync for video/lip sync, MusicGen 3B for music, Qwen 2.5 14B for orchestration; adds hardware budget, build plan, and time/cost estimates.
- **v2** (2026-12-08): re-evaluates with newer models — YuE2-3B replaces MusicGen (local, beats Suno v6), MiniMax H3 Ref2VA replaces Wan 2.1 + LatentSync (API-only, ~4 GPUs locally), H3-Image added as optional hero-plate API, Qwen4-35B-A3B replaces Qwen 2.5 14B.
- **v3** (2026-12-08): corrects H3 local feasibility — pruned INT8 (20.97 GB) runs on a single 16 GB A4000 via 80 GB RAM offload (slow), API stays the fast path; adds a single 8 GB remote GPU as a parallel worker (audio/depth/draft/triage); documents the multi-GPU reset bug (#15760) and US license caveat.
- **v4** (2026-12-09): upgrades the 8 GB remote LLM from Qwen 2.5 7B to Qwen 3.5 9B (Q4_K_M, multimodal); promotes H3-Image API to the recommended hero-plate path (16 refs, 4K, $0.02–0.08/image) while FLUX.1 stays the local workhorse (H3-Image won't fit and its license excludes US local use).
- **v5** (2026-12-09): adds Qwen-Image 2.1 (Turbo) GGUF Q4_K_M as a local stills complement (~10 GB VRAM, 2K, 10-ref editing, RGBA, stylized/text strength) running in parallel with FLUX.1; adds cheaper Qwen-Image API hero plates; flags the Qwen Research License (non-commercial only).
- **v6** (2026-12-10): uses both A4000s for H3 — data-parallel (two ComfyUI instances, 2× throughput, default) plus Comfy-H3-MultiStream (~1.70× per clip, bit-identical); documents the #15760 reset-bug mitigation (kernel 7.1.8 + iommu=pt + driver 615.71.09, ~1/5 residual), A4000 limits (no sparse attention, no FP8, no Ampere validation), and the `--disable-dynamic-vram` correction.
- **v6.1** (2026-12-11): adds the porting plan (§8) — porting the `claudia-bot` repo (branch `Local-Claudia`) to local open models; the repo is the porting skeleton (provider-agnostic data contracts, provider abstraction as the seam, reusable audio/render/avsync/relay code). See `docs/initial-research/repo_claudia_bot_local_port.md`.
