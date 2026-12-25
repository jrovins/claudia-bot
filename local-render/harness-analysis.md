# Harness Analysis: Big Brain, Orchestrator, and Skill Porting

**Date:** 2026-12-11
**Status:** draft for review — to be merged into the main analysis & planning docs after one more review.
**Companion docs:** `system-architecture.md` (whole system), `docs/design-implementation/big_brain_model_comparison.md`,
`docs/initial-research/production_orchestrator.md`, `docs/initial-research/harness-research.md`.

This doc fleshes out the three open harness/workflow questions:
1. Is a large "big brain" model (via Colibri) worth it vs Qwen4-35B-A3B?
2. What is the right always-on production orchestrator?
3. Do we port the original `claudia-bot` MCP server + skills, or do it all in the orchestrator?

---

## 1. Big brain model — CONFIRMED: no big brain, no Colibri, no async escalation

**Decision (CONFIRMED): no big brain. Keep Qwen4-35B-A3B as the orchestrator. Do NOT add Colibri, and do NOT add an async big-brain escalation. Genuinely hard steps are run through Qwen4-35B-A3B in **async mode** (fire the request, let it run in the background, take the answer when it's done) — no second model, no extra engine, launched with the highest thinking/reasoning effort.**

The premise that a big brain is "only 5–20× slower" is **wrong by an order of magnitude**. On this
hardware (80 GB RAM, 2× A4000, NVMe), the big brains that are *clearly* better than Qwen4 decode at
**0.1–0.8 tok/s** versus Qwen4's ~100 tok/s — that is **~100–1000× slower**, not 5–20×. A 1,000-token
creative plan takes **30 minutes to several hours**, not a few extra seconds. That turns "the
occasional hard step" into a wall.

**Key numbers (Colibri-measured, on our class of machine):**

| Model | License | DeepSWE | AutomationBench | Local speed (est.) | vs Qwen4 |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (baseline) | Apache 2.0 | 61.8 | **57.9 (best of set)** | ~80–100 tok/s | 1× |
| Qwen3.8-Flash-Next (full) | — | 58.7 | — | ~2–4 tok/s | 25–50× slower, NOT clearly better |
| Qwen3.8-Flash-Next 2-bit | — | 58.7 | — | ~35–55 tok/s | 2–3× slower, NOT clearly better |
| **DeepSeek-V4.1-Flash** | **MIT** | **74.2** | 54.8 | ~0.2–0.5 tok/s | 200–500× slower |
| **MiMo-V2.6-Pro** | **MIT** | 71.9 | 53.1 | ~0.7–0.9 tok/s | 110–140× slower, **sees video** |
| DeepSeek-V4-Flash | — | — | — | ~1.5 tok/s | ~65× slower |
| GLM-5.2 / 5.3 | 5.3 custom | ≤ Qwen4 | — | ~1–1.5 tok/s | 70–100× slower, not clearly better |
| Kimi K3 / K3.1 Pro | custom | — | 30.8 | ~0.1 tok/s | ~1000× slower, far below Qwen4 |
| Mistral-Large-4 | — | — | — | ~1.2–1.4 tok/s | ~70× slower |
| Qwen3.8-Max | not open-weight | — | — | — | n/a |

**Why Qwen4-35B-A3B wins for the orchestrator role:**
- On **AutomationBench-AA (57.9)** — the agentic/automation benchmark closest to orchestration —
  Qwen4 is **the best of the entire candidate set** (next is DeepSeek-V4.1-Flash at 54.8).
- It is **multimodal (image + video)** with **1M-token context** and **Apache 2.0**.
- At ~100 tok/s it is interactive; every clearly-better big brain is 100–1000× slower.

**How hard steps are handled (CONFIRMED):** no second model. A genuinely hard step (a tough
creative-direction call, a complex EDL) is run through **Qwen4-35B-A3B in async mode** — the
orchestrator fires the request with the highest thinking/reasoning effort and lets it run in the background (Qwen4 at ~100 tok/s handles a long
reasoning/plan in seconds-to-minutes, not the 30-min-to-hours a big brain would take), then takes the
answer when it completes. This keeps the stack to a single LLM engine and matches the "keep it simple"
priority.

**Colibri verdict (CONFIRMED): not used.** No big brain means no Colibri. **Stick with Ollama** (already
in use) for all LLM serving — it covers Qwen4-35B-A3B (orchestrator) and Qwen 3.5 9B (triage on Machine
2) comfortably.

---

## 2. Production orchestrator — n8n (Queue Mode) primary, Windmill fallback, Temporal upgrade path

**Decision: self-hosted n8n in Queue Mode.** It is the simplest tool that genuinely covers every
requirement, and it matches the "keep it simple" priority.

**Why n8n:**
- **Visual DAG editor** — one workflow per pipeline stage (music, stills, video, lip-sync, render),
  orchestrated by a parent workflow. Maps 1:1 onto the pipeline.
- **Native HTTP nodes** — call ComfyUI's `/prompt`/`/history`/`/view`, the MiniMax H3 API, and the
  Ollama/image APIs directly. Code nodes (JS/Python) per step.
- **Two-machine relay** — Queue Mode = `n8n main` + Postgres + Redis + N workers (all Docker). Run a
  worker on each machine; pin GPU jobs to the right worker. This is the two-machine job relay.
- **Human-approval gates** — native **Wait node** ("Resume on Webhook Call"). You POST to the resume
  URL from a small UI/Slack/email link. (Caveat: with multiple workers the resume webhook has
  historically been the flakiest part — keep approval waits on the main machine's flow and test the
  exact pattern before relying on it overnight.)
- **Retries / errors** — per-node "Retry on Fail" (count + backoff), error workflows, manual re-run.
- **Scheduling** — cron triggers (overnight batch), event triggers (webhook from a job finishing).
- **License:** Sustainable Use License (fair-code) — free for self-hosted internal use. Fine here.
- **Status 2026:** actively developed (v2.0 out, v3.0 beta), ~214k stars, one-command Docker.

**How long GPU jobs are handled:** use the **submit → wait for callback → continue** pattern
(POST to ComfyUI `/prompt`, then a Wait/webhook or poller resumes the flow when the job finishes).
Never hold a GPU job inside a single node call for minutes.

**Fallback: Windmill** (AGPL, code-first). Native queues + cron + **built-in approval steps** (a
cleaner approval UX than n8n's wait-webhook), very low ops burden (single Docker container). Use it
if you'd rather write Python scripts than drag nodes, or if the visual canvas fights you.

**Upgrade path (only if durability actually hurts): Temporal** (MIT). Durable execution with replay
survives crashes mid-pipeline; human approval = `workflow.signal()`. But it's a much heavier stack
(server + Postgres + your own worker code) — not "simple". Move here only if crash-recovery of long
runs becomes a real pain.

**Rejected:** Prefect/Dagster (data pipelines, no built-in human-approval gate, no visual editor),
LangGraph (agent framework, good for stateful agents but you build the relay/scheduler/approval UI
yourself), Inngest/Trigger.dev (cloud-first), Argo/Flyte (K8s).

**Bottom line:** **n8n Queue Mode** as the always-on production orchestrator. **Windmill** as the
code-first fallback. **Temporal** only if durability becomes a real problem.

---

## 3. Skill porting — port the `slop` code + the creative-prompt skills + the MCP; split by layer

**The original `claudia-bot` is a Grok Bot template made of three parts:**
1. **`slop`** — a Python CLI that does the actual work (`slop audio`, `slop board`, `slop gen`,
   `slop edit`, `slop render`, `slop gpu`, `slop relay`).
2. **`skills/*/SKILL.md`** — agent skills with **built-in prompts** that tell the agent how to run
   each stage (song, storyboard, plates, clips, render-and-review, taste, mv-director, etc.).
3. **A read-only MCP server** (claudia.gallery) for the character canon, wiki, real prompts, and
   current recipe.

**Do we port the skills, or do it all in the orchestrator? → Both, split by layer.**

| What | Where it goes | Why |
|---|---|---|
| **Deterministic steps** (audio analysis, EDL bookkeeping, generation API calls, render, retry logic) | **Orchestrator** (n8n) + **ported `slop` code** | Reliable, cheap, auditable. Do NOT put these in agent prompts. |
| **Judgment / creative steps** (concept pitches, lyrics, prompt writing, taste, review verdicts, the questions to ask the operator) | **prime-agent skills** (ported from the SKILL.md files) | These are exactly the built-in prompts the user asked about. Port them. |
| **Reusable code** (`slop audio`, `slop board`, `slop render`, `slop gpu`) | **Port directly** into the pipeline | Tested Python that does the heavy lifting the LLM would otherwise re-derive. Highest-value reuse. |
| **claudia.gallery MCP** (read-only) | **Connect to prime-agent** (and optionally the orchestrator) | Character truth, canon, real prompts. |
| **`engine/`** (JS/Chromium render) | **Port/adapt** as the render layer | CPU render, unchanged across versions. |

**What to port first (priority order):**
1. **`slop audio`** (demucs/wav2vec2/whisper/librosa wrappers) → the 8 GB box's audio-analysis server.
2. **`slop board`** (shots.json / EDL management) → the orchestrator's state layer.
3. **`slop render` + `engine/`** → the render layer.
4. **`slop gpu`** (server/worker/proto) → reference for the two-machine relay (or replace with n8n workers).
5. **Creative-prompt skills** (song, storyboard, plates, clips, render-and-review, taste) → prime-agent skills.

**What NOT to port:** the Grok-specific relay/turn-rule machinery (the "one fat turn per stage",
"the bot cannot wake itself" workarounds) — those exist because Grok Bot can't wake itself.
prime-agent and n8n don't have that limitation, so the relay agent collapses into prime-agent
directing the orchestrator directly.

**Recommendation:** port the `slop` code modules we need, port the **creative-prompt skills** into
prime-agent, connect the claudia.gallery MCP, and implement the deterministic DAG in n8n. Do not try
to do everything in agent prompts (fragile, costly) or everything in the orchestrator (loses the
creative judgment).

---

## 4. Decisions summary

| Question | Decision | Rationale |
|---|---|---|
| Big brain via Colibri? | **CONFIRMED: No.** No big brain, no Colibri, no async escalation. | Clearly-better big brains are 100–1000× slower (0.1–0.8 tok/s vs ~100); Qwen4 is best on AutomationBench. Hard steps run through **Qwen4 in async mode, at the highest thinking effort**. |
| LLM serving | **Ollama** (already in use) | Covers Qwen4-35B-A3B + Qwen 3.5 9B. Keep it simple. |
| Production orchestrator | **CONFIRMED: n8n (Queue Mode)** primary; Windmill fallback; Temporal upgrade if durability hurts | Simplest tool covering queue, two-machine relay, retries, human-approval gates, cron, and API calls. n8n 3.0 stable (2026-11-26); Wait node v1.2. See `docs/initial-research/orchestration-research.md`. |
| prime-agent role | **Research / planning / interactive directing** (not production runtime) | Confirmed by user. |
| Skill porting | **Port `slop` code + creative-prompt skills + claudia.gallery MCP; split by layer** | Deterministic → orchestrator; creative → prime-agent skills; reusable code → port directly. |

---

## 5. Decisions status

1. **n8n Wait-node / human-approval** — pattern confirmed in `docs/initial-research/orchestration-research.md`
   (Wait node v1.2; route resume webhooks through the main instance; one Wait node per approval).
   Still test the exact resume-webhook flow on our two-worker setup before relying on it overnight.
2. **Async big-brain escalation** — **CONFIRMED: not added.** Hard steps run through Qwen4 in async
   mode at the highest thinking effort. No Colibri.
3. **Skill porting scope** — to finalize (which `slop` modules and SKILL.md prompts to port first:
   music, stills, video, render, review).
4. **claudia.gallery MCP** — to confirm reachable/readable and what it exposes (canon, real prompts,
   recipe).
