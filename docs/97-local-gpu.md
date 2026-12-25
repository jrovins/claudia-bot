# 97 · Local render: the `local` provider (ComfyUI on your own GPUs)

The `local` provider runs the whole generation pipeline on your own GPUs through a local
ComfyUI — no OpenRouter, Higgsfield, Suno, or Midjourney. It is an **additional** choice, not
a replacement: every remote provider still works as before. Cost is $0; the only resource is
VRAM and wall time.

This doc is the single authoritative reference for the local pipeline. The per-stage how-tos
live in the stage docs (linked below); the machine-specific install record and the phase-by-phase
design notes live in the `local-render/` directory (beside `docs/`, in this repo).

## 1. What is local

| Stage | Command | Local model | Stage doc |
|---|---|---|---|
| Song | `slop gen song --local` | YuE2-3B (m-a-p, 3.58 B) | `10-song.md` § Local song |
| Stills (plates) | `slop gen image --local --stills-model qwen\|flux` | Qwen-Image 2.1 Turbo (default) / FLUX.1 dev | `51-plates-api.md` § Local stills |
| Sung/motion clips | `slop clip submit/poll --provider local` | H3 Ref2VA (MiniMax, INT8 ConvRot) | `60-clips.md` §6.6 |
| Word alignment | `slop analyze` (whisper fallback) | faster-whisper-large-v3 (local) | `20-analysis.md` |

All three generation providers share **one submit-then-poll pattern** and **one GPU hand-off**
(§3). A local take records `est_usd=0.0` and a `time_est_min`; `describe_cost` shows "~N min on
the GPUs" instead of dollars.

## 2. The provider seam

`clips.py` dispatches on `c["provider"]`. For `local`:

- `submit()` → `_submit_local`: preflight checks (ComfyUI reachable, input files exist, GPUs
  free), GPU hand-off (§3), stage the start plate + song window into ComfyUI's `input/`, build
  the H3 Ref2VA graph, submit, record a $0 take.
- `poll()` → local branch: poll ComfyUI by prompt id, download the finished MP4, mark the take
  delivered, run the avsync check.

The local path needs **no tunnel** — ComfyUI reads the plate and window files directly from
disk (hosted providers send the window as an HTTPS URL). The clip's start plate is the
reference image and the song window the reference audio; H3 sings to it and generates its own
soundtrack, so `slop clip sync` (avsync) decides how much of the take stays in the cut.

## 3. The GPU hand-off (the core constraint)

The orchestrator runs on **Ollama**, which keeps its model resident on the same GPUs. H3 and
FLUX each need **both** render GPUs free for the whole render, so if Ollama reloads the model
mid-render the render OOMs. The hand-off:

1. **Stop the Ollama *service*** (`sudo systemctl stop ollama`) — a plain `ollama stop <model>`
   only unloads the model; the service stays up and reloads it on the next request. With the
   service down, nothing can reload the model.
2. `handoff()` then unloads any lingering model and waits for the GPUs to free (polls
   `nvidia-smi` until each card is under ~2 GB). It sleeps **30 s** before stopping the model so
   the harness can flush in-flight traffic (stopping mid-turn can drop the orchestrator's own
   connection).
3. Run exactly **one** ComfyUI render.
4. `sudo systemctl start ollama` only **after** the render is delivered.

**Standalone pattern — one bash command** (mirrors `slop clip batch`, which does this for a set
of clips):

```bash
source ~/.claudia/env.sh 2>/dev/null
sudo systemctl stop ollama
slop -p <project> clip submit <clip> --yes
slop -p <project> clip poll <clip> --wait 900
sudo systemctl start ollama
```

- The in-code `submit()`/`poll()` intentionally do **not** stop the service themselves — the
  orchestrator runs on it, so doing so from inside the Python process would break its own
  connection. The service stop/start lives in the bash wrapper (or in `batch()`, which runs as
  its own process).
- **Poll loop:** `slop clip poll --wait 900` returns when the window expires even if the render
  is still running. Loop the poll until the output contains "delivered" or "failed", *then*
  restart Ollama — otherwise the restart reloads the model and OOM-kills ComfyUI mid-render.
- `sudo` is passwordless on the reference box; the wrapper relies on that.

## 4. Measured profile (2× A4000 16 GB, no NVLink, 80 GB RAM)

| Job | Request | Wall (cold, incl. hand-off) | Peak VRAM |
|---|---|---|---|
| **H3** | 124 frames, 1344×768, ref-to-video | ~750 s (~12.5 min) | 15.5 + 13.3 GB (both cards) |
| **FLUX** | 1344×768, 20 steps | ~447 s (~7.5 min) | 15.5 + 13.3 GB (both cards) |
| **Qwen-Image 2.1** | 1344×768, 8 sigmas | ~85 s | 15.3 GB (one card) |
| **YuE2** | 45–90 s song | ~65–76 s | ~4.5 GB (one card, flat) |

What the numbers mean:

- **H3 and FLUX span both cards** (the UNET + text encoders don't fit one 16 GB card, so
  ComfyUI splits them). They are the only jobs that need both cards free for the whole render —
  hence the hard constraint: **no orchestrator-model request during an H3 or FLUX render.**
  Launch the render with `bash()` and end the turn; no LLM work until the completion notice.
- **Qwen stills and YuE2 fit one card** and are session-safe — they tolerate the orchestrator
  model on the other card. Qwen is the fastest still (~85 s); YuE2 VRAM is flat from 45 s to
  90 s (a 3–5 min full song is untested but the trend suggests it fits).
- The ~15.3/13.3 GB baseline seen on both cards is the orchestrator model; `handoff()` stops it
  before every render, so the peaks above are the render's own allocations.

## 5. GPU selection

`SLOP_GPU_*` env vars (resolved by `slop/gpu/config.py`, the single source of truth for which
GPUs local renders use):

- `SLOP_GPU_UUIDS="uuid1,uuid2"` — explicit, wins (stable across index changes).
- `SLOP_GPU_INDICES="0,1"` — explicit by `nvidia-smi` index.
- auto-detect: every card with `memory.total` ≥ 16 GB.

UUIDs are preferred over indices: `nvidia-smi` indices shift when cards come or go, while UUIDs
are stable.

Other env vars: `SLOP_COMFYUI_URL` (default `http://127.0.0.1:8188`), `SLOP_COMFYUI_INPUT_DIR`
(default `~/ComfyUI/input`), `SLOP_OLLAMA_HANDOFF_MODEL` (the model to stop before a render;
`""` disables).

## 6. Constraints

1. **One H3 render at a time** — one ComfyUI process; a second submit tears down the first.
2. **No orchestrator-model request during an H3 or FLUX render** (both span the cards).
3. **Keep the render GPUs free** for the render window — no other GPU workload.
4. **`iommu=pt` + a newer driver** mitigates the H3 multi-GPU reset bug (ComfyUI #15760); on a
   stock kernel/driver, sustained multi-GPU H3 may need a reboot. See the install record in
   `../local-render/installation-notes.md`.

## 7. Licence notes

- **YuE2-3B**: CC BY-NC 4.0 + creator permission (fine for personal/creator use incl.
  monetizing your songs; commercial product use needs a license).
- **Qwen-Image 2.1**: Qwen Research License — **non-commercial only**.
- **H3 / FLUX / Depth-Anything-V2-Small / wav2vec2 / Whisper**: per their own licences.

## 8. Where to read more

- Per-stage how-tos: `10-song.md` (YuE2), `51-plates-api.md` (Qwen/FLUX), `60-clips.md` §6.6
  (H3), `20-analysis.md` (local whisper).
- Setup: `96-setup-and-hardware.md` § Local GPU stack.
- Failures: `99-failures.md` § Local GPU / Ollama hand-off.
- Machine-specific install record + phase design notes: the `local-render/` directory (beside `docs/`).
