# Next Steps — Unblocking the Local Port

Working plan to move from "planned" to "running." Based on the confirmed decisions (n8n Queue Mode
orchestrator, no big brain/Colibri, Qwen4 async at highest thinking effort, both A4000s for H3) and the
cloned `claudia-bot` repo (branch `Local-Claudia`). Machine state checked 2026-12-12.

**Question answered up front: do we do a local setup, or just install instructions?**
Both — but in this order:
1. **First, a short local setup pass on the main machine** (ComfyUI venv + H3 nodes, model downloads,
   n8n Docker stack). This is the unblocking work; it's mostly downloads and config, not code.
2. **Then write the install instructions as we go** — each step below is written so it becomes the
   permanent `INSTALL.md` for the project (and the `Local-Claudia` branch's setup). The repo's own
   `bin/setup.sh` + `slop doctor` pattern is the template: idempotent, re-runnable, self-checking.
3. **Install locations are decided below** (they matter for the ComfyUI extra-model-paths, the n8n
   volumes, and the 8 GB relay).

---

## 1. Current machine state (checked 2026-12-12)

| Item | State |
|---|---|
| GPUs (main machine) | 2× RTX A4000 16 GB + 1× Quadro K1200 4 GB (the K1200 is unused by this project) |
| Driver / kernel | NVIDIA 580.196.07, kernel 7.0.0-48-generic |
| `iommu=pt` | **NOT set** (not in `/proc/cmdline`) — needed for the #15760 multi-GPU mitigation |
| RAM | 78 GiB total, ~55 GiB available |
| Disk | `/` 522 GB free (NVMe, 1 TB Sabrent — the only NVMe; a 2nd NVMe is **not** coming soon); `/home` 2.7 TB free (SATA); `/srv` **4.5 TB free** (5.5 TB SATA) |
| Ollama | Running on :11434. Has `qwen3.5-9b-prime` (6.6 GB). **No Qwen4-35B-A3B yet** |
| ComfyUI | Installed at `~/ComfyUI`, **v0.46.0** (no venv yet, `ComfyUI-H3-MultiStream` node in place, not running) |
| claudia-bot | Cloned at `claudia-bot/` (branch `Local-Claudia`), `slop` imports OK, **no venv yet** |
| Docker | 29.9.2, running, no n8n/postgres/redis containers yet |
| 8 GB remote machine | **Not set up yet — will take a few days.** Plan around its absence: audio analysis, depth, and triage run on the main machine (CPU / A4000) until it arrives |

## 2. Install locations (decision)

| What | Where | Why |
|---|---|---|
| ComfyUI | `~/ComfyUI` (existing) | already there; keep it |
| ComfyUI venv | `~/ComfyUI/venv` | repo convention |
| ComfyUI models | `/srv/models/comfy/...` (symlinked into `~/ComfyUI/models/`) | H3 checkpoints (~21 GB INT8 + VAEs), FLUX.1, Qwen-Image 2.1 — large checkpoints on the 4.5 TB-free `/srv` SATA drive, not the 522 GB NVMe root |
| H3 custom nodes | `~/ComfyUI/custom_nodes/` | Comfy-H3-MultiStream (primary), H3VM (fallback) |
| claudia-bot | `claudia-bot/` (CWD, existing) | the porting repo; work on `Local-Claudia` |
| claudia-bot venv | `claudia-bot/.venv` (uv) | `bin/setup.sh` pattern; editable install |
| slop home | `~/.claudia` | `SLOP_HOME`: cache, fonts, chromium, onboard state |
| slop projects | `~/slop/projects` | `SLOP_PROJECTS` |
| n8n (Docker) | containers `n8n`, `n8n-postgres`, `n8n-redis`; volumes under `/var/lib/docker/volumes/claudia_n8n_*` | main machine; one labeled worker per machine |
| Ollama models | Ollama's default store, with `OLLAMA_MODELS=/srv/models/ollama` | Qwen4-35B-A3B INT4 (~22 GB), Qwen 3.5 9B already present — keep the growing model store off the NVMe root |
| 8 GB remote | its own `~/ComfyUI` (optional draft server) + Ollama `qwen3.5:9b` | audio/depth/draft/triage |

Rationale: the only NVMe (1 TB) is the system drive with 522 GB free — keep it for the OS, the
ComfyUI code, and the claudia-bot checkout, and put the large, slowly-changing model weights on
`/srv` (4.5 TB free SATA) via `OLLAMA_MODELS` and a symlinked ComfyUI models dir. The 2nd NVMe is not
coming soon, so do not plan around it; `/srv` is the model home. Keep the claudia-bot checkout in the
project CWD (version-controlled with the porting work), and n8n in Docker volumes (state isolated,
easy to rebuild).

## 3. Phase 0 — Prerequisites (unblocks everything)

1. **Set `iommu=pt`** (main machine): add to GRUB (`GRUB_CMDLINE_LINUX="iommu=pt"`), `update-grub`,
   reboot. Required for the #15760 multi-GPU H3 mitigation (kernel 7.1.8 + iommu=pt + driver
   615.71.09). *Note: current driver is 580.196.07 — decide whether to also move to 615.71.09 as part
   of the same reboot; the mitigation was verified with 615.71.09.*
2. **8 GB machine: not set up yet (a few days out).** Defer it: no LAN address needed now. Until it
   arrives, the main machine does its jobs — audio analysis (htdemucs/wav2vec2/faster-whisper run on
   CPU or an A4000 via the repo's audio profile), depth maps, and Qwen 3.5 9B triage (already in
   Ollama as `qwen3.5-9b-prime`).
3. **n8n worker topology (staged)**: start with n8n main + Postgres + Redis + **one labeled worker on
   the main machine only** (all jobs, incl. audio, run here). Add the 8 GB box as a second labeled
   worker in Phase C once it's set up — both workers point at the main's Postgres/Redis over the LAN.
   (Per the orchestration research: route resume webhooks through the main instance; one Wait node per
   approval.)

## 4. Phase A — Local model + engine setup (main machine)

1. **ComfyUI venv + H3 nodes**
   - `uv venv ~/ComfyUI/venv` (**Python 3.12/3.13** — the MultiStream node is tested on those); install
     ComfyUI deps (torch cu12x pinned, as the repo does).
   - **DONE (2026-12-12):** `ComfyUI-H3-MultiStream` is in `~/ComfyUI/custom_nodes/` (moved from the
     project dir). It needs no extra deps, and the installed ComfyUI **0.46.0 ≥ 0.35.0** requirement
     is met. (GPL-3.0 node pack; it ships no model weights.)
   - **DONE (2026-12-12):** `~/ComfyUI/venv` (uv, Python 3.12.16) with all requirements installed —
     torch **2.15.0+cu132**, CUDA available, **both A4000s visible** (15.6 GB each). ComfyUI boots
     cleanly and the node registers: `H3MultiStream`, `H3MSGPUSet`, `H3MSTextEncoderCache`,
     `H3MSVAECache`, `H3MSVAESplitDecode`, `H3MSReleaseResources`, alongside the native
     `MiniMaxH3ReferenceToVideo` (Ref2VA) and the rest of the H3 node set (1136 node types total).
   - **DONE (2026-12-12):** H3 checkpoints downloaded to `/srv/models/comfy/MiniMax-H3/` (51 GB
     total) and symlinked into `~/ComfyUI/models/`. Verified visible to ComfyUI via the API:
     `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`,
     `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`,
     `vae/minimax_h3_video_vae_fp16.safetensors`, `vae/minimax_h3_audio_vae_fp32.safetensors`.
   - Download FLUX.1 dev int8 + the Claudia LoRA; Qwen-Image 2.1 Turbo GGUF Q4_K_M (~9–10 GB) —
     same `/srv/models/comfy/` location.
   - **DONE (2026-12-12):** smoke test — 5 s H3 Ref2VA clip on **both** A4000s via MultiStream,
     11 m 22 s end-to-end, valid MP4 (video+audio). Finding: H3 *generates* its soundtrack (sings
     to the reference audio) — the production flow needs the `avsync` divergence check. See
     `installation-notes.md` §5.1 and `docs/design-implementation/smoke-test-instructions.md`.
2. **Ollama: pull Qwen4-35B-A3B INT4** (~22 GB; PLE table offloads to the 80 GB RAM) with `OLLAMA_MODELS=/srv/models/ollama` set (move the existing store there first if you want all
   models off the NVMe). Confirm ~100 tok/s. Qwen 3.5 9B is already present (`qwen3.5-9b-prime`).
3. **Update Ollama** (to-do #7) and set up a **higher-temperature creative-writing model**
   (to-do #1): a small always-on model (e.g. Qwen 3.5 9B with `temperature` ~1.0–1.2 in the
   Ollama model config) for lyric/prompt drafting, separate from the Qwen4 orchestrator.
4. **claudia-bot setup**
   - `cd claudia-bot && bin/setup.sh` (uv venv, pinned deps, fonts, chromium) — or `uv venv .venv` +
     `uv pip install -e .[full]` manually.
   - `slop doctor` — confirm the toolkit is healthy.
   - Set `SLOP_HOME=~/.claudia`, `SLOP_PROJECTS=~/slop/projects`.
5. **n8n stack (Docker)**
   - `docker compose` with n8n main + Postgres + Redis; named volumes; one labeled worker on the main
     machine.
   - Build the first workflow skeleton: song ingest → analyze → board → plates → clips (submit to
     ComfyUI) → Wait node (poll `/history`) → avsync → render → review gate.
   - Test the Wait-node resume flow across workers before relying on it overnight.

## 5. Phase B — The port (code, on `Local-Claudia`)

1. ✅ **`local`/`comfyui` provider** in `slop/gen/comfyui.py` (submit `POST /prompt`, poll
   `GET /history`, download). Wired into `clips.submit(provider="local")` + `_submit_local`,
   `poll()` local branch, `--provider local` CLI choice. **B.1 done 2026-12-13** — needs an
   end-to-end test with a real locked clip (B.1 test).
2. **Local music provider** (YuE2-3B) in the `slop/gen/song.py` shape. (Model downloaded:
   `yue2_3b_int8_convrot.safetensors` + `sheetsage2_bf16.safetensors`, symlinked into ComfyUI.)
3. **H3 GPU profile** in `slop/gpu/profiles.py` (make the "documented only" `video-local` profile
   real).
4. **Time/VRAM gate** replacing the spend gate for local runs.
5. **Mocked ComfyUI client test** in `tests/fixtures/gen/` (existing pattern) + a local-provider
   integration test under a VRAM cap. `pytest -q` from repo root is the safety net.
6. **Stills provider** (FLUX.1 dev int8 + Qwen-Image 2.1 Turbo GGUF) for plates — same
   submit-poll pattern. (Models downloaded + symlinked.)

## 6. Phase C — 8 GB remote box (deferred — machine not set up yet, ~a few days)

1. OS update (to-do item 3).
2. Ollama `qwen3.5:9b` (triage LLM — note: `qwen3.5-9b-prime` already runs this role on the main machine until now).
3. Audio-analysis server: demucs + wav2vec2 + faster-whisper + librosa (the repo's `slop/gpu` audio
   profile, or the `slop analyze` CPU path over the LAN).
4. Optional: SDXL draft server, depth server (Depth-Anything-V2-Small).
5. Join the n8n worker pool (labeled worker pointing at the main's Postgres/Redis).

## 7. Phase D — First end-to-end local run

- A Quick-tier song → finished video, fully local ($0), through the n8n workflow with the local
  provider. Acceptance = the repo's own bar: `slop doctor` clean + one Quick-tier run end to end.
- Measure: H3 clip time on one A4000, then both (data-parallel), then MultiStream; avsync hold on H3
  takes; total film time vs the API baseline.

## 8a. VRAM heads-up (checked 2026-12-12)

Ollama currently has **`qwen3.8-mtp-draft3` loaded on BOTH A4000s** (~15.3 GB + ~13.2 GB) — it is the
model this harness's subagents run on, so it is in active use. Before the H3 smoke test (and any H3
run), **unload it first** (`ollama stop qwen3.8-mtp-draft3` or set `OLLAMA_KEEP_ALIVE` short); H3's
pruned INT8 DiT needs ~20 GB of VRAM across both cards plus the 80 GB RAM offload, and the two cards
must be free.

## 8. Open decisions to confirm before starting

1. **Driver upgrade**: move to 615.71.09 (the verified mitigation driver) in the same reboot as
   `iommu=pt`? (Recommended: yes.)
2. **8 GB machine** — not set up yet (a few days). Nothing needed now; Phase C starts when it's ready.
3. **n8n worker count**: start with one worker on the main machine only, add the 8 GB worker in
   Phase C? (Recommended: yes — fewer moving parts first.)
4. **ComfyUI version pin** — **resolved (2026-12-12):** installed ComfyUI is 0.46.0; the MultiStream
   node requires ≥ 0.35.0. No action needed.
5. **Qwen4-35B-A3B source**: which GGUF (INT4, ~22 GB) to pull — confirm the exact HF repo/quant.

## 9. to-do.txt cross-reference (2026-12-12, after cleanup)

| to-do item | Status / where it lives |
|---|---|
| 1. Higher-temperature creative model | Phase A.2 (new item 3) |
| 2. Qwen 9B + 8 GB card on remote | Phase C (deferred — machine not set up yet) |
| 3. Update remote Linux | Phase C (deferred) |
| 7. Update Ollama | Phase A.2 (new item 3) |
| 8. Consolidate docs | **Done** — v1–v5 rollup + v6 consolidated reference + changes logs (2026-12-11) |
| 9. 2nd NVMe + Colibri setup | **Deferred / obsolete** — 2nd NVMe not coming soon; Colibri dropped (no big brain, confirmed). Models go on `/srv` instead |
| 11. Document consolidation & cleanup | **Done** — `research/` + `archive/` + CWD pattern (2026-12-10/11) |
| 13. Requirements document | Open — after the harness docs are finalized (see 14/17) |
| 14/17. Merge harness-analysis + system-architecture into master docs | Open — drafts confirmed (n8n, no big brain, Qwen4 async); pending one more review, then merge |
| 15. Review/revise main arch doc | Open — after the merge |
| 16. Cross-reference + map requirements, bibliography | Open — with the requirements doc (13) |
| 18. Design docs + implementation notes per subcomponent | Open — `tldr/next-steps.md` is the first implementation note; `docs/initial-research/repo_claudia_bot_local_port.md` covers the provider port |
| 19–20. Documentation policy + strategy policy (global skills) | Open — policy work, after the docs are stable |
| Product selection process doc | Open — small doc; n8n/ComfyUI/model choices are the first entries |
| Skill porting plan | Open — scope in `tldr/harness-analysis.md` §3 (slop code + creative-prompt skills + MCP, split by layer) |
| MCP in skills (claudia.gallery) | Open — confirm reachable/readable, then add as a skill |
| Update documentation dependencies | Open — with the documentation policy (19) |

## 10. Suggested order of attack (what to do first)

1. Phase 0: `iommu=pt` + driver reboot. (One reboot, unblocks multi-GPU H3.)
2. Phase A.1: ComfyUI venv + H3 nodes + checkpoints; single-A4000 H3 smoke test. (The highest-risk
   item — proves local video works at all.)
3. Phase A.2–A.3: Ollama Qwen4 pull; claudia-bot `bin/setup.sh` + `slop doctor`.
4. Phase A.4: n8n Docker stack + first workflow skeleton (single worker on the main machine).
5. Phase B: the `local`/`comfyui` provider (code).
6. Phase D: first end-to-end local run (main machine only; audio/depth/triage on the main box).
7. Phase C: 8 GB box — **deferred until it's set up (a few days)**; then add it as a second n8n
   worker and move audio/depth/draft jobs off the main machine.

Each phase's steps double as the permanent `INSTALL.md` content — write it as we execute.
