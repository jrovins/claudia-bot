# Big-Brain Model Comparison vs. Qwen4-35B-A3B
> Official: `../docs/97-local-gpu.md` (model choice summary).


**Purpose:** Decide whether a larger local "big brain" model is worth the added size/speed
penalty for a video-production pipeline's creative-direction / reasoning / orchestration
tasks (scoring a song, writing an EDL, making creative calls, multi-step planning).

**Target machine:** 2× 16 GB NVIDIA A4000 (32 GB total VRAM, no NVLink), 80 GB RAM, fast NVMe.
Big MoE models are served by **Colibri** (JustVugg/colibri), which streams experts from disk,
so total size is a *speed* cost, not a hard limit.

**Baseline orchestrator:** Qwen4-35B-A3B — 56B total / 3.8B active MoE, Apache 2.0, 1M-token
native context, multimodal (image+video), ~100 tok/s at 38K context. Benchmarks:
DeepSWE v1.1 **61.8**, AutomationBench-AA **57.9**.

---

## TL;DR verdict

**Keep Qwen4-35B-A3B as the orchestrator. Do NOT add a big brain as an interactive second brain.**

The premise that a big brain is "5–20× slower" is **wrong by an order of magnitude**. On this
hardware the clearly-better big brains decode at **0.1–0.8 tok/s** versus Qwen4's ~100 tok/s —
that is **~100–1000× slower**, not 5–20×. A 1,000-token creative plan on a big brain takes
**30 minutes to several hours**, not a few extra seconds. That turns "the occasional hard step"
into a wall, not a cost.

The one honest escape hatch: use a big brain in **async / batch mode**, not interactively. Fire a
hard creative-direction or EDL request and wait 10–60 min for a materially better answer. If you
want that, the two best picks are:

- **DeepSeek-V4.1-Flash** (552B / 8–16B active, **MIT**, 1M ctx, image+text, CED arch) — the
  strongest big brain overall: DeepSWE **74.2**, Terminal-Bench 2.1 **90.6**, Terminal-Bench 3.0
  43.3, NL2Repo 64.0, HLE w/ tools 63.9, AutomationBench 54.8. ~0.2–0.5 tok/s on 80 GB RAM.
- **MiMo-V2.6-Pro** (1.02T / 42B active, **MIT**, 1M ctx, **omni: text+image+video+audio**) — the
  only clearly-better big brain that actually *sees video* (relevant for a video pipeline):
  DeepSWE **71.9**, Terminal-Bench 2.1 **89.9**, Terminal-Bench 4.0 34.9, AutomationBench 53.1,
  OSWorld 82.0. ~0.7–0.9 tok/s on 80 GB RAM.

**Do not buy into:** GLM-5.2/5.3 (DeepSWE at or below Qwen4; GLM-5.3 has a custom non-permissive
license; 744B is the slowest of the "good" ones), Kimi K3 (2.8T, ~0.1 tok/s, custom license,
AutomationBench 30.8 — far below Qwen4), Qwen3.8-Max (not open-weight), and Qwen3.8-Flash-Next
(not clearly better than Qwen4 — DeepSWE 58.7 < 61.8).

---

## The speed reality check (this is the whole story)

Colibri's README publishes measured decode speeds on named machines. The relevant ones:

| Machine | CPU | RAM | GPU | Disk |
|---|---|---|---|---|
| **A** | Ryzen 7 PRO 8700GE (8c) | 61–64 GB DDR5 | integrated Radeon 780M | NVMe |
| **C** | Threadripper 3945WX | — | RTX 3070 8 GB | — |
| **D** | i5-13500 | 62 GB | RTX PRO 4000 Blackwell 24 GB | 2× NVMe (md) |

**Our machine (2× A4000 32 GB, 80 GB RAM, NVMe) sits between A and D** — more RAM than A, a bit
more VRAM than D. For the *large* models the disk sets the speed (Colibri: "a fast NVMe drive
helps most"); the GPU only helps with the dense layers and the resident expert tier. So expect
our numbers to land in the same band as the A/D measurements below.

Measured decode speeds (from Colibri README tables):

| Model | Size | Measured decode | On our box (est.) | vs Qwen4 (~100 tok/s) |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (baseline) | 56B/3.8B | 78–106 tok/s CUDA, 61–65 Vulkan, 9.6–13 CPU (D) | **~80–100 tok/s** | 1× |
| Qwen3.8-Flash-Next (full) | 125B+51B/6B | 1.91–2.56 tok/s CPU, 3.99 int4 (A) | ~2–4 tok/s | ~25–50× slower |
| Qwen3.8-Flash-Next **IQ2_XS (2-bit)** | 125B+51B/6B | 55.8–56.6 CUDA, 36.3–36.7 Vulkan (D) | **~35–55 tok/s** | ~2–3× slower |
| DeepSeek V4 Flash | 284B/13B | 0.93–1.24 CPU; 1.5–1.6 CUDA (RTX 5080, 2 NVMe) | ~1.5 tok/s | ~65× slower |
| DeepSeek V4.1 Flash | 552B/8–16B | 0.21–0.24 tok/s (16c CPU, 68% experts in RAM) | ~0.2–0.5 tok/s | ~200–500× slower |
| MiMo-V2.6 Flash | 309B/15B | 2.34–3.37 tok/s (A, CPU) | ~2.5–3.5 tok/s | ~30–40× slower |
| MiMo-V2.6 Pro | 1.02T/42B | 0.66–0.79 tok/s (A, CPU) | ~0.7–0.9 tok/s | ~110–140× slower |
| GLM-5.2 | 744B/40B | 0.05–0.1 cold (25 GB laptop); 1.83 (128 GB Ryzen AI Max); 9.0–9.2 (6× RTX 5090) | ~1–1.5 tok/s | ~70–100× slower |
| GLM-5.3 | 744B/40B | not measured (same engine as 5.2) | ~1–1.5 tok/s | ~70–100× slower |
| GLM-5.3-Flash | 321B | ~20 s/token warm, 44 s cold (6c, 25 GB, ordinary disk) ≈ 0.05 tok/s | ~0.05–0.2 tok/s | ~500–2000× slower |
| Kimi K3 | 2.8T/104B | ~9.4 s/token (~0.106 tok/s), experts at 6.3 GB/s | ~0.1 tok/s | ~1000× slower |
| Kimi K3.1 Pro | 2.8T/104B | not measured | ~0.1 tok/s | ~1000× slower |
| Mistral-Large-4 | 1T/52B | 1.34–1.36 CUDA, 1.16–1.17 Vulkan (D) | ~1.2–1.4 tok/s | ~70× slower |

**Takeaway:** every big brain that is *clearly* better than Qwen4 on the agentic/coding benchmarks
decodes at **0.1–0.8 tok/s** here. The only models that decode near Qwen4 speed (Qwen3.8-Flash-Next
2-bit at ~40–55 tok/s) are **not** clearly better — its DeepSWE is 58.7, below Qwen4's 61.8.

---

## Baseline: Qwen4-35B-A3B

| | |
|---|---|
| Params | 56B total / 3.8B active MoE |
| License | Apache 2.0 |
| Context | 1M tokens native |
| Multimodal | Yes — image + video |
| Local speed | ~100 tok/s at 38K ctx (Colibri: 78–106 CUDA, 61–65 Vulkan) |
| DeepSWE v1.1 | **61.8** |
| AutomationBench-AA | **57.9** |

Note: on **AutomationBench-AA (57.9)** — the agentic/automation benchmark closest to
orchestration — Qwen4-35B-A3B is **the best of the whole candidate set** (next best is
DeepSeek-V4.1-Flash at 54.8). It is also competitive on DeepSWE. It is a strong orchestrator.

---

## Candidate big brains

### 1. DeepSeek-V4.1-Flash — *strongest big brain overall (recommended async big brain)*

| | |
|---|---|
| Params | 552B backbone / 8–16B active, MoE, **Causal Encoder-Decoder (CED)** |
| License | **MIT** |
| Context | 1M tokens |
| Multimodal | Yes — image + text |
| Local speed (Colibri) | 0.21–0.24 tok/s (16c CPU, 68% experts in RAM) → **~0.2–0.5 tok/s on 80 GB RAM** |
| Speed vs Qwen4 | ~200–500× slower |

Benchmarks (DeepSeek card, max reasoning effort, DSH Minimal, 1M ctx):
- DeepSWE v1.1 **74.2** (vs Qwen4 61.8) — clearly better
- Terminal-Bench 2.1 **90.6**, Terminal-Bench 3.0 **43.3**, Terminal-Bench 4.0 **51.8**
- NL2Repo-Bench **64.0**, ProgramBench (Almost@1) 20.3
- HLE w/ tools **63.9**, AutomationBench **54.8**, Agent's Last Exam **31.8**
- GPQA Diamond 90.9, MMLU-Pro 73.5, SimpleQA-Verified 55.2, HumanEval 79.4, GSM8K 93.0

**Read:** The single best "hard step" model on coding/agentic. MIT license, 1M context,
multimodal. The catch is speed: 0.2–0.5 tok/s means a 1,500-token EDL/creative plan is
~1–2 h on this box. Use it **async**, not in the loop.

### 2. MiMo-V2.6-Pro — *best if the big brain must see video*

| | |
|---|---|
| Params | 1.02T total / 42B active MoE (4.1% active) |
| License | **MIT** |
| Context | 1M tokens |
| Multimodal | **Omni — text + image + video + audio** |
| Local speed (Colibri) | 0.66–0.79 tok/s (A, CPU) → **~0.7–0.9 tok/s on 80 GB RAM** |
| Speed vs Qwen4 | ~110–140× slower |

Benchmarks (Xiaomi card):
- DeepSWE v1.1 **71.9** (vs Qwen4 61.8) — clearly better
- Terminal-Bench 2.1 **89.9**, Terminal-Bench 4.0 **34.9**
- AutomationBench v1.0.6 **53.1**, Toolathlon-Verified 76.9, OSWorld-Verified 82.0, JobBench 62.0
- AA Intelligence Index v4.3: **46.3**

**Read:** The only clearly-better big brain with **native video understanding** — the one that
actually matches a video-production pipeline (it can watch the footage, not just read a script).
Slightly slower than DSV4.1-Flash per token (1.02T vs 552B) but the video modality is the
differentiator. Use it **async** for the rare step that needs to *see* the video.

### 3. DeepSeek-V4-Flash — *fastest of the "good" big brains, but not clearly better*

| | |
|---|---|
| Params | 284B total / 13B active MoE |
| License | **MIT** |
| Context | 1M tokens |
| Multimodal | Yes — image + text |
| Local speed (Colibri) | 0.93–1.24 CPU; 1.5–1.6 CUDA (RTX 5080, 2 NVMe) → **~1.5 tok/s on our box** |
| Speed vs Qwen4 | ~65× slower |

Benchmarks (DeepSeek card):
- DeepSWE v1.1 **54.4** (vs Qwen4 61.8) — **worse**
- SWE-bench Pro 57.3–58.6, Terminal Bench 2.0 **75.1**, GPQA Diamond **94.3**, HLE **44.4**
- LiveCodeBench **93.5**, MMLU-Pro 73.5, HumanEval 76.8, BrowseComp 85.9

**Read:** The fastest clearly-open big brain (~1.5 tok/s), but its DeepSWE (54.4) is *below*
Qwen4. It is not an upgrade on the orchestration/agentic axis. Not worth the 65× penalty.

### 4. GLM-5.3 — *strong on coding, but slow, text-only, and custom license*

| | |
|---|---|
| Params | 744B total / 40B active MoE (256 experts, 8+1 active), DeepSeek Sparse Attention |
| License | **custom "glm-5.3"** (NOT clearly permissive — review before commercial use) |
| Context | 1M tokens (evaluated at 300K) |
| Multimodal | **No — text only** |
| Local speed (Colibri) | not measured; same engine as GLM-5.2 → **~1–1.5 tok/s on 80 GB RAM** |
| Speed vs Qwen4 | ~70–100× slower |

Benchmarks (Z.ai card, GLM-5.3 column):
- DeepSWE v1.1 **66.9** (vs Qwen4 61.8) — better
- Terminal-Bench 2.1 **88.2**, Terminal-Bench 3.0 **28.3**
- NL2Repo 58.0, ProgramBench (Almost Solved) 19.0, FrontierSWE 78.1
- HLE w/ Tools **62.5**, GDPval-AA v2 **1769**, AutomationBench **48.2** (vs Qwen4 57.9 — worse)

**Read:** Post-training on the GLM-5.2 base; strong on hard SWE/Terminal, but text-only,
slower than DSV4.1-Flash, and its custom license is a real constraint for a product pipeline.
Not the pick.

### 5. GLM-5.2 — *below Qwen4 on DeepSWE*

| | |
|---|---|
| Params | 744B total / 40B active MoE |
| License | **MIT** |
| Context | 1M tokens |
| Multimodal | **No — text only** |
| Local speed (Colibri) | 0.05–0.1 cold (25 GB laptop); 1.83 (128 GB Ryzen AI Max); 9.0–9.2 (6× RTX 5090) → **~1–1.5 tok/s on our box** |
| Speed vs Qwen4 | ~70–100× slower |

Benchmarks (Z.ai card): DeepSWE **46.2** (vs Qwen4 61.8 — **worse**), SWE-bench Pro 62.1,
Terminal Bench 2.1 81.0, GPQA-Diamond 91.2, HLE 40.5.
**Read:** Not clearly better than Qwen4 (DeepSWE lower), text-only, slow. Skip.

### 6. GLM-5.3-Flash — *too slow to matter*

| | |
|---|---|
| Params | 321B, 45 layers + MTP, vision tower |
| License | (check card) |
| Local speed (Colibri) | ~20 s/token warm, 44 s cold (6c, 25 GB, ordinary disk) ≈ **0.05 tok/s** |
| Speed vs Qwen4 | ~500–2000× slower |

**Read:** A mid-size "Flash" GLM but it needs a shard-by-shard conversion and still decodes at
~0.05 tok/s. Not a practical big brain on this box.

### 7. Kimi K3 / K3.1 Pro — *largest, slowest, custom license, weak on automation*

| | |
|---|---|
| Params | **2.8T** total / **104B** active MoE (16 of 896 experts), KDA + AttnRes |
| License | **custom "kimi-k3"** (NOT clearly permissive) |
| Context | 1M tokens |
| Multimodal | Yes — text + image + video |
| Local speed (Colibri) | ~9.4 s/token ≈ **0.106 tok/s** (experts at 6.3 GB/s) → **~0.1 tok/s on our box** |
| Speed vs Qwen4 | ~1000× slower |

Benchmarks (Moonshot card, Kimi K3 column):
- DeepSWE **67.5** (vs Qwen4 61.8) — better
- ProgramBench **77.8**, Terminal-Bench 2.1 **88.3**, FrontierSWE **81.2**, SWE-Marathon **42.0**
- BrowseComp **91.2**, GPQA Diamond 93.5, HLE-Full 43.5/56.0
- AutomationBench **30.8** (vs Qwen4 57.9 — **far worse**), JobBench 54.3

**Read:** The frontier open model on coding/SWE/research, and it sees video — but at 2.8T it is
the slowest by far (~0.1 tok/s → a 1,000-token answer is ~3 h), its license is custom, and its
AutomationBench (30.8) is far below Qwen4. Not a practical orchestrator or realistic "hard step."

### 8. Qwen3.8-Flash-Next — *fast when quantized, but NOT clearly better than Qwen4*

| | |
|---|---|
| Params | 125B + 51B n-gram / **6B active**, 48 layers, DeltaNet + MTP (n-gram-indexed, not classic MoE) |
| License | **custom "qwen-community-1.0"** |
| Context | 1M tokens (official variant) |
| Multimodal | Yes — vision |
| Local speed (Colibri) | full: 1.91–2.56 tok/s CPU, 3.99 int4 (A); **IQ2_XS 2-bit: 55.8–56.6 CUDA, 36.3–36.7 Vulkan (D)**; IQ3_XXS 3-bit: 41.5 CUDA, 33 Vulkan |
| Speed vs Qwen4 | full ~25–50× slower; **2-bit quant ~2–3× slower (≈ Qwen4 speed)** |

Benchmarks (Qwen card): DeepSWE 1.1 **58.7** (vs Qwen4 61.8 — **worse**), SWE-bench Pro 62.5,
SWE-bench Multilingual 81.0, IFBench 81.3, GPQA Diamond 91.7, HLE 35.9, LiveCodeBench v6 91.9.
**Read:** The one big model that runs at near-Qwen4 speed (2-bit quant, ~40–55 tok/s on a 24 GB
card). But it is *not* an upgrade — DeepSWE is below Qwen4 and it shares the Qwen family. It is a
fast sibling, not a big brain.

### 9. Qwen3.8-Max — *does not exist as open weight*

Checked Hugging Face: `Qwen/Qwen3.8-Max` returns 401 (not a public open-weight repo). It is an
API-only "official" model built on Qwen3.8-Flash-Next. **Not a local candidate.**

### 10. Others (for completeness)

- **Mistral-Large-4** (1T / 52B active): 1.34–1.36 tok/s CUDA, 1.16–1.17 Vulkan (D). ~70× slower;
  not clearly better; not in scope.
- **Inkling** (975B, Thinking Machines): 0.25 tok/s (Ryzen 9 7900, 187 GB, RTX A6000). Too slow.
- **MiMo-V2.6-Flash** (309B / 15B active, MIT, omni): DeepSWE 67.9, Terminal-Bench 2.1 87.6,
  AutomationBench 52.3; **2.34–3.37 tok/s (A, CPU) → ~2.5–3.5 tok/s on our box (~30–40× slower)**.
  The Flash tier of the omni model — a reasonable *fast-ish* omni option if you want video
  understanding without going to the 1.02T Pro, at ~3 tok/s.

---

## Comparison table (agentic/creative-relevant benchmarks + local speed)

Reference: Qwen4-35B-A3B = DeepSWE 61.8, AutomationBench-AA 57.9, ~100 tok/s.

| Model | Total/Active | License | Ctx | Modal | DeepSWE | AutoBench | TermBench 2.1 | Local speed (est.) | vs Qwen4 |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (base) | 56B/3.8B | Apache 2.0 | 1M | img+vid | **61.8** | **57.9** | — | ~100 tok/s | 1× |
| **DeepSeek-V4.1-Flash** | 552B/8–16B | MIT | 1M | img+txt | **74.2** | 54.8 | 90.6 | ~0.2–0.5 tok/s | ~200–500× slower |
| **MiMo-V2.6-Pro** | 1.02T/42B | MIT | 1M | **omni (vid+aud)** | **71.9** | 53.1 | 89.9 | ~0.7–0.9 tok/s | ~110–140× slower |
| Kimi K3 | 2.8T/104B | custom | 1M | img+vid | 67.5 | 30.8 | 88.3 | ~0.1 tok/s | ~1000× slower |
| GLM-5.3 | 744B/40B | custom | 1M | text | 66.9 | 48.2 | 88.2 | ~1–1.5 tok/s | ~70–100× slower |
| MiMo-V2.6-Flash | 309B/15B | MIT | 1M | omni | 67.9 | 52.3 | 87.6 | ~2.5–3.5 tok/s | ~30–40× slower |
| DeepSeek-V4-Flash | 284B/13B | MIT | 1M | img+txt | 54.4 | — | 75.1 | ~1.5 tok/s | ~65× slower |
| GLM-5.2 | 744B/40B | MIT | 1M | text | 46.2 | — | 81.0 | ~1–1.5 tok/s | ~70–100× slower |
| Qwen3.8-Flash-Next (2-bit) | 125B+51B/6B | custom | 1M | img | 58.7 | — | — | ~40–55 tok/s | ~2–3× slower |
| GLM-5.3-Flash | 321B | (check) | — | img | — | — | — | ~0.05 tok/s | ~500–2000× slower |
| Qwen3.8-Max | — | API-only | — | — | — | — | — | n/a | n/a |

Bold = clearly better than Qwen4 on that axis. "—" = not reported in the card I pulled.

---

## The core question, answered

**Is there a model CLEARLY and meaningfully better than Qwen4-35B-A3B on creative-direction /
reasoning / orchestration, such that the speed penalty is worth it for the occasional hard step?**

**On the orchestration/automation axis specifically — no.** Qwen4-35B-A3B is actually the
*best* of the set on AutomationBench-AA (57.9), the benchmark closest to multi-step
orchestration. Every big brain scores lower on it (DSV4.1 54.8, MiMo Pro 53.1, GLM-5.3 48.2,
Kimi K3 30.8). On DeepSWE the big brains win (74.2 / 71.9 / 67.5 / 66.9 vs 61.8), but DeepSWE is
hard SWE *coding*, not creative direction or EDL writing.

**On speed — the premise is off by an order of magnitude.** The clearly-better big brains are
**100–1000× slower**, not 5–20×. At 0.1–0.8 tok/s, "the occasional hard step" is a 30-minute-to-
several-hour wait, not a small tax. Colibri makes size a speed cost rather than a hard limit —
true — but the cost is far steeper than the 5–20× assumed.

**So: Qwen4-35B-A3B is good enough as the orchestrator.** Do not add an interactive big brain.

**The one legitimate use: async escalation.** When you hit a genuinely hard step — a complex
multi-shot EDL, a hard creative call, a long multi-step plan — and you can wait 10–60 min,
route that single step to a big brain in batch mode and take the better answer. That is a
*second brain you consult occasionally*, not one you talk to in real time.

---

## Recommendation

1. **Orchestrator: keep Qwen4-35B-A3B.** It is fast (~100 tok/s), Apache 2.0, 1M context,
   multimodal (image+video), and the best of the set on the agentic/automation benchmark.
   It is the right "always-on" brain.

2. **Optional async big brain (only if you want it):**
   - **Default pick: DeepSeek-V4.1-Flash** (MIT, 552B, 1M ctx, image+text). Best overall
     hard-step quality: DeepSWE 74.2, Terminal-Bench 2.1 90.6, NL2Repo 64.0. ~0.2–0.5 tok/s.
   - **If the hard step must watch the video: MiMo-V2.6-Pro** (MIT, 1.02T, omni incl video+audio).
     DeepSWE 71.9, Terminal-Bench 2.1 89.9. ~0.7–0.9 tok/s. This is the only clearly-better
     big brain with native video understanding — the best match for a video-production pipeline.
   - **If you want a faster omni option and can accept ~3 tok/s: MiMo-V2.6-Flash** (MIT, 309B,
     omni). DeepSWE 67.9, Terminal-Bench 2.1 87.6.

3. **Skip:** GLM-5.2/5.3 (text-only, slow, GLM-5.3 custom license, DeepSWE at/below Qwen4),
   Kimi K3 (2.8T, ~0.1 tok/s, custom license, AutomationBench 30.8), Qwen3.8-Max (not open
   weight), Qwen3.8-Flash-Next (not clearly better than Qwen4).

4. **Practical note on the hardware:** with 80 GB RAM you can hold a large fraction of the big
   models' experts in RAM (Colibri holds the rest in a GPU expert tier / streams from NVMe).
   That is why DSV4.1-Flash and MiMo-V2.6-Pro land at 0.2–0.9 tok/s rather than 0.05. But it is
   still 100×+ slower than Qwen4 — which is exactly why the big brain belongs in the async
   lane, not the interactive loop.

---

## What I could not fully verify / caveats

- **GLM-5.3-Flash license** — not captured from the card; verify before use.
- **GLM-5.2/5.3 exact active-param count** — 40B active per third-party sources (Z.ai card does
  not state it in the text I pulled); Colibri confirms 744B total.
- **Qwen4-35B-A3B Terminal-Bench / other agentic numbers** — the parent supplied DeepSWE 61.8 and
  AutomationBench-AA 57.9; I did not independently pull a Qwen4 card (it is not in the Colibri
  candidate set's benchmark tables).
- **VideoMME / IFEval / BFCL / MMLU-Pro / LiveCodeBench** — I captured what the cards reported
  (GPQA, MMLU-Pro, LiveCodeBench, HLE, AIME, GSM8K, HumanEval, Terminal-Bench, DeepSWE,
  SWE-bench Pro, NL2Repo, AutomationBench, BrowseComp, OSWorld, JobBench). VideoMME and IFEval
  were not present in the pulled cards for most models; IFBench (Qwen) was.
- **Speed estimates for "our box"** are extrapolations from Colibri's named machines (A and D),
  which bracket our hardware (80 GB RAM, 32 GB VRAM). The big models are disk-bound, so the
  exact NVMe speed and how much of the model fits in RAM are the main variables.
