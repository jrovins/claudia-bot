# Cluadia System Architecture

**Date:** 2026-12-10
**Status:** working draft — the "big brain" model decision and the final orchestrator choice are pending
(`docs/design-implementation/big_brain_model_comparison.md`, `docs/initial-research/production_orchestrator.md`) and will be folded in
after one more review, then merged into the main analysis & planning docs.

This doc describes the **whole system**: the two machines, every component, the data flow, and how the
original `claudia-bot` toolkit maps onto it. It complements `analysis_open_weight_claudia.md` (model choices) and
`planning_open_weight_claudia.md` (implementation phases).

---

## 1. The two machines

| | Machine 1 (main) | Machine 2 (remote) |
|---|---|---|
| GPU | 2× NVIDIA A4000 (16 GB each, no NVLink) | 1× 8 GB GPU |
| RAM | 80 GB | modest (8 GB-class) |
| Storage | fast NVMe | local |
| Role | Heavy generation + orchestration | Dedicated parallel worker (no local VRAM contention) |
| Network | — | Reached from Machine 1 over a job relay |

Machine 2 never competes for Machine 1's VRAM — it runs an **independent task in parallel** for the
whole duration of a render. That is the strategic point: it is a force multiplier, not a bottleneck.

---

## 2. Component layers

The system has four layers. Each is a separate concern; the original `claudia-bot` maps onto them as
noted.

### Layer A — Inference servers (serve the models)
| Component | Runs | Serves |
|---|---|---|
| **ComfyUI** (0.43+) | Machine 1, both A4000s | **H3 video** (Ref2VA, data-parallel / MultiStream), Qwen-Image-2.1 stills. HTTP API (`/prompt`, `/history`, `/ws`). |
| **Ollama** | Machine 1 (and 2) | **The only LLM engine** (no Colibri, no big brain): Qwen4-35B-A3B (orchestrator; hard steps run through it in **async mode at the highest thinking effort**), Qwen 3.5 9B (triage on Machine 2). OpenAI-compatible API. |
| **Image APIs** | cloud | H3-Image hero plates, Qwen-Image-2.1 hero plates (license-clean for commercial). |

### Layer B — Production orchestrator (the always-on runtime)
The deterministic, two-machine DAG: music → stills → video → lip sync → audio analysis → render.
Needs a task queue + relay between machines, state/EDL management, retries, human-approval gates,
and API calls to ComfyUI + the LLM/image servers.
- **CONFIRMED: n8n (self-hosted, Queue Mode)** — primary. Windmill fallback; Temporal upgrade path only if durability hurts. See `docs/initial-research/production_orchestrator.md` and `docs/initial-research/orchestration-research.md`.
- This is the "always-on production orchestrator". **prime-agent is NOT this layer.**

### Layer C — Agent / directing layer (interactive)
- **prime-agent** — research, planning, and interactive directing (what we've used it for). It
  drives the orchestrator, inspects outputs, debugs a failed H3 run, edits a YuE2 score, and iterates.
  It is **not** the production runtime.
- The original `claudia-bot` "Grok Bot + relay" role maps here: a thin agent that passes the operator's
  words to the production, shows what it posts, and runs the jobs it asks for.

### Layer D — Media engine (render)
- JS + headless Chromium + ffmpeg (the `engine/` in `claudia-bot`), CPU-only. Unchanged across versions.
- The original `slop render` / `engine/src/*` is the reference implementation to port/adapt.

---

## 3. The data flow (one music video)

```
[Operator / prime-agent]
        │  (directs, approves at gates)
        ▼
[Production orchestrator — n8n/LangGraph]   ← state: project.json, EDL, shots.json, decisions
        │
        ├─(1) Music ──► YuE2-3B (Machine 1, A4000)  ──► song.wav + editable ABC score
        │                (LLM score-revision loop: Qwen4 / big-brain critiques → re-render)
        │
        ├─(2) Stills ──► FLUX.1 dev + LoRA (A4000)  ──► identity-locked plates
        │                Qwen-Image-2.1 (A4000)     ──► 2K / multi-ref / text / RGBA
        │                H3-Image / Qwen-Image API  ──► hero plates
        │                SDXL (Machine 2)          ──► drafts
        │
        ├─(3) Video ──► H3 Ref2VA (both A4000s, data-parallel / MultiStream)  ──► singing clips
        │                H3 API (cloud)            ──► fast / 2K / Context-IR clips
        │                Wan 2.1 + LatentSync      ──► $0 local fallback
        │
        ├─(4) Audio analysis ──► demucs + wav2vec2 + faster-whisper + librosa (Machine 2)
        │                          ──► stems, word alignment, beat map, verification
        │
        ├─(5) Depth / mattes ──► Depth-Anything-V2-Small, SAM2 (Machine 2 / local)
        │
        ├─(6) Review / QA ──► LLM (Qwen4 / big-brain) + faster-whisper  ──► pass/fail, re-render list
        │
        └─(7) Render ──► JS + Chromium + ffmpeg (CPU)  ──► final video
```

**State:** a plain-file project store (the original uses `project.json`, `shots.json`, `edl.json`,
`DECISIONS.md`, `RUNS.md`). The orchestrator owns this state; prime-agent reads/edits it when directing.

**Gates:** human-approval checkpoints (pick a take, approve a hero plate, approve the song before
video). The original's "owner gate" pattern (record the answer with `slop decide '<words>' --by owner`)
maps to an approval node in the orchestrator.

---

## 4. Mapping the original `claudia-bot` toolkit

The original is a **Grok Bot template** made of three parts: a Python CLI (`slop`) that does the work,
a set of **agent skills** (`skills/*/SKILL.md`) with built-in prompts that tell the agent how to drive
`slop`, and a **relay** that passes the operator's words to a production agent (Claude Code/Opus or
Codex). It also uses a **read-only MCP server** (claudia.gallery) for the character canon.

| Original piece | What it is | Where it goes in our system |
|---|---|---|
| `slop` CLI (`slop audio`, `slop board`, `slop gen`, `slop edit`, `slop render`, `slop gpu`, `slop relay`) | The actual work: audio analysis, board/EDL, generation, edit, render, GPU routing, relay | **Port/adapt** into our pipeline as the reusable code (audio, board/EDL, render, GPU worker). This is the highest-value thing to reuse. |
| `skills/*/SKILL.md` (song, storyboard, plates, clips, render-and-review, taste, mv-director, etc.) | Agent prompts: how to run each stage, the questions to ask, the gates, the prompts | **Port as prime-agent skills** for the interactive-directing layer (Layer C). These carry the built-in prompts the user asked about. |
| `claudia-relay` skill + `slop relay` | The operator↔production bridge (pass words verbatim, show posts, claim/run jobs) | Maps to **prime-agent directing** + the **orchestrator's job queue**. We don't need a separate relay agent if prime-agent drives the orchestrator directly. |
| `docs/*.md` (00-overview … 99-failures) | Deep playbooks per stage + known failures | **Reference** for porting the prompts and the failure modes. Keep as reference docs. |
| `engine/` (JS/Chromium render) | The render engine | **Port/adapt** as Layer D (CPU render). |
| claudia.gallery **MCP** (read-only) | Character canon, wiki, real prompts, current recipe | **Connect as an MCP** to prime-agent (and optionally the orchestrator) for character truth. |
| `slop gpu` (server/worker/proto) | GPU job routing between machines | Maps to the **orchestrator's two-machine relay** (or our own job queue). |

### Do we port the skills, or do it all in the orchestrator?
**Both, split by layer:**
- **Deterministic steps** (audio analysis, EDL bookkeeping, generation calls, render, retry logic) go
  in the **orchestrator** (Layer B) — reliable, cheap, auditable. Do NOT put these in agent prompts.
- **Judgment / creative steps** (concept pitches, lyrics, prompt writing, taste, review verdicts, the
  questions to ask the operator) go in **prime-agent skills** (Layer C) — these are exactly the prompts
  the original embedded in its SKILL.md files. Port those.
- **Reusable code** (`slop audio`, `slop board`, `slop render`, `slop gpu`) is the best thing to port
  directly — it's tested Python that does the heavy lifting the LLM would otherwise re-derive.

**Recommendation:** port the `slop` code modules we need (audio, board/EDL, render, GPU worker), port
the **creative-prompt skills** into prime-agent, connect the claudia.gallery MCP, and implement the
deterministic DAG in the orchestrator. Do not try to do everything in agent prompts (fragile, costly)
or everything in the orchestrator (loses the creative judgment).

---

## 5. Decisions (CONFIRMED where marked; see `tldr/harness-analysis.md`)

1. **Big brain model** — **CONFIRMED: no big brain, no Colibri, no async escalation.** Keep
   Qwen4-35B-A3B as the sole orchestrator LLM; hard steps run through it in **async mode at the highest thinking effort**.
   (Clearly-better big brains are 100–1000× slower.) → `docs/design-implementation/big_brain_model_comparison.md`.
2. **Production orchestrator** — **CONFIRMED: n8n (Queue Mode)** primary; Windmill fallback;
   Temporal upgrade only if durability hurts. n8n 3.0 stable (2026-11-26); Wait node v1.2.
   → `docs/initial-research/production_orchestrator.md`, `docs/initial-research/orchestration-research.md`.
3. **Skill porting** — **port `slop` code + creative-prompt skills + claudia.gallery MCP; split by
   layer** (deterministic → orchestrator, creative → prime-agent skills). Scope to finalize.
   → `tldr/harness-analysis.md`.

---

## 6. One-line architecture

> **prime-agent** directs (research/planning/interactive, with ported creative-prompt skills + the
> claudia.gallery MCP); **n8n (Queue Mode)** runs the deterministic two-machine DAG using ported `slop`
> code; **ComfyUI** serves H3 video + Qwen-Image; **Ollama** serves the LLMs (Qwen4-35B-A3B orchestrator —
> hard steps in async mode at the highest thinking effort — and Qwen 3.5 9B triage); **Machine 2** runs audio/depth/drafts in parallel;
> **JS + Chromium + ffmpeg** renders. (No Colibri / no big brain.)
