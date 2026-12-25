# Phase B Design: the `local` (ComfyUI) provider
> Official: `../docs/97-local-gpu.md` (provider seam, hand-off) + `../docs/60-clips.md` §6.6.


Status: B.1 IMPLEMENTED (2026-12-13). Companion to `docs/initial-research/repo_claudia_bot_local_port.md`.

## B.1 implementation (done 2026-12-13, branch Local-Claudia)

- `slop/gen/comfyui.py` — new module: `ComfyUI` HTTP client (`submit`/`poll_status`/`poll_wait`/
  `download_output`), `build_workflow` (clip → H3 Ref2VA graph, 24 fps, 124–362 frames, 1344×768,
  H3MultiStream on), `_stage` (copies plate + window into `~/ComfyUI/input/`), `handoff`
  (`ollama stop`, env `SLOP_OLLAMA_HANDOFF_MODEL`), `weight_cache_warm` (time estimate proxy).
  Env: `SLOP_COMFYUI_URL` (default 8188), `SLOP_COMFYUI_INPUT_DIR`.
- `slop/gen/clips.py` — `submit()` dispatches `local` → `_submit_local` (stages, submits, records
  a $0 take with `time_est_min`); `poll()` gained a local branch (`_pending_local` + download +
  delivered status); provider validation in `set_fields` and `submit` now accepts `local`.
- `slop/gen/cli.py` — `--provider` choices now `openrouter|higgsfield|local`.
- Verified: modules import cleanly, CLI shows the new choice, syntax OK. NOT yet run end-to-end
  (needs a locked clip in a project — that's the B.1 test).

## The seam (verified in code, v0.3.7, branch Local-Claudia)

`clips.py` dispatches on `c["provider"]`:

- `submit()` (line ~1250): `if c["provider"] == "higgsfield": return _submit_higgsfield(...)`
  else the OpenRouter path (build body → estimate → ledger → `vid.submit(client, body)` →
  `_new_take(provider="openrouter", id=job_id, status="submitted")`).
- `poll()` (line ~1525): polls OpenRouter jobs by id; Higgsfield takes are polled by the bot
  (`jobs_wait`) and land via `ingest()`.
- `ingest()` (line ~1622): attaches a finished result file/URL to a take (used by Higgsfield).
- Provider validation appears in 3 places: `set_fields` (line ~782), `submit` (line ~2514),
  and CLI `--provider` choices (`slop/gen/cli.py` line 529).
- Cost: `clip_cost`/`describe_cost`/`ledger.check_budget` are all provider-aware; OpenRouter
  estimates USD, Higgsfield estimates credits.
- Audio: OpenRouter needs an HTTPS URL for the song window (tunnel); Higgsfield uploads via
  connector. **Local needs neither** — ComfyUI reads the window file directly from disk.

## Design: `local` provider = submit-then-poll, same as OpenRouter but local

New module `slop/gen/comfyui.py`:

- `ComfyUI` client: `submit(workflow: dict) -> prompt_id`, `poll(prompt_id) -> status dict`,
  `download(prompt_id, node_id) -> bytes`, base URL from env `SLOP_COMFYUI_URL`
  (default `http://127.0.0.1:8188`).
- `build_h3_workflow(c, project, pdir) -> dict`: maps a locked clip onto the H3 Ref2VA graph:
  - `prompt` ← `c["body"]["prompt"]` (with `<Picture 1>`/`<Audio 1>` tags for ref image/audio)
  - `length` ← frames for `c["body"]["duration"]` at 24 fps (duration 3–15 s → 72–362 frames,
    inside the trained 124–362 range; sub-124 clips pad to 124 and cut)
  - `width`/`height` ← project aspect (1344×768 for 16:9)
  - `ref_images` ← the clip's start plate (`c["start"]`)
  - `ref_audios` ← the clip's song window wav (`c["window"]["wav"]`)
  - H3MultiStream enabled (both A4000s), weight_cache on
- `submit_local(pdir, c, ...)`:
  1. preflight-style checks (ComfyUI reachable, input files exist, GPUs free — `nvidia-smi` check
     or just warn)
  2. GPU hand-off: `ollama stop <orchestrator model>` (env `SLOP_OLLAMA_HANDOFF_MODEL`, default
     `qwen3.8-mtp-draft3`) — the workflow owns the hand-off, but the provider does it too so
     `slop clip submit` works standalone
  3. copy the plate + window into `~/ComfyUI/input/` (or pass absolute paths — ComfyUI's
     LoadImage/LoadAudio accept only `input/` names, so copy + rename)
  4. `ComfyUI().submit(workflow)` → `prompt_id`
  5. `_new_take(provider="local", id=prompt_id, status="submitted", model="h3-ref2va",
     est_usd=0.0)`; ledger record with `est_usd=0.0` (local = no API cost; the "cost" is time)
- `poll_local(pdir, c, ...)`: `ComfyUI().poll(prompt_id)`; on completion, download the MP4 from
  the SaveVideo node, move it into the project's `takes/` dir, mark the take `done`, and run the
  avsync check (Phase B.2).
- `ingest` path: not needed for local (poll handles it), but `slop clip ingest` stays as the
  manual escape hatch.

## Wiring (3 small edits, add-don't-rewrite)

1. `clips.py submit()`: add `elif c["provider"] == "local": return _submit_local(pdir, c, yes=yes, resolution=res)`
2. `clips.py poll()`: add a local branch that calls `poll_local` for local takes
3. provider validation (3 spots) + CLI choices: add `"local"` to the tuples/choices
4. `slop/gen/__init__.py`: export the new module (check how higgsfield/openrouter are exposed)

## Cost/ledger

Local takes record `est_usd=0.0` and a `time_est_min` field (from the smoke test: ~11 min for
5 s with a cold weight cache, ~4 min warm). `describe_cost` shows "~N min on both A4000s"
instead of dollars. `gate_ok`/budget checks pass trivially (no money), but the **time/VRAM
gate** (planning_v6 §7) is enforced in `_submit_local`: refuse if another H3 job is in flight
(one ComfyUI process = one H3 render at a time on the two cards).

## Phasing

- **B.1** (this step): `comfyui.py` client + `build_h3_workflow` + `_submit_local` + wiring.
  Test: `tools/test_comfyui_local.py` (module-level, synthetic clip) via
  `tools/run_b1_test.sh`. **B.1 CONFIRMED end-to-end (2026-12-13)**: a clean 124-frame
  render to MP4 (`~/ComfyUI/output/claudia/test_local_00001_.mp4`, 5.17 s, 1344×768,
  h264+aac, 24 fps) — same behavior as the smoke test, including the generated
  (not copied) soundtrack.
  Three failure modes were found and fixed in the provider (all committed):
  1. `ollama stop` returns immediately but the weights linger (and any request reloads
     them) → `handoff()` stops the loaded model(s) and polls `nvidia-smi` until both
     A4000s are actually free.
  2. Any request to the orchestrator model *during* the render window reloads it onto
     both A4000s → OOM on the first sampling step. The provider now owns the full
     lifecycle so no external coordination is needed: `submit()` = teardown → handoff →
     fresh ComfyUI; `poll_wait()` tears ComfyUI down on completion/error.
  3. Post-render degradation: a surviving ComfyUI process keeps the H3 model on the
     A4000s; when the orchestrator model loads on top, `llama-server` offloads ~30% to
     CPU (1–2 words/s, 1500% CPU). Fixed by the same per-render teardown — the GPUs are
     free before the orchestrator model reloads. (Seen twice; previously 'fixed' by
     reboot, which only worked because it killed ComfyUI.)
- **B.2** (DONE 2026-12-13): avsync integration for local takes. `avsync.check` was already
  provider-agnostic (any delivered take with `file` + `ref_audio`), so the integration was:
  (1) sung local takes now carry `needs_sync` (like Higgsfield finalize), so `slop clip
  describe` tells the orchestrator to run `slop clip sync`; (2) the delivered message notes
  that H3 *generated* its own track, so the sync result is read as "where it followed the
  window", not "did it copy it". **Validated on the real B.1 render**
  (`/tmp/test_local_take.mp4` vs `claudia_test_local_window.wav`): `mode=resynth`,
  `lag_ncc=0.051` (not a copy), `diverges=true` — avsync correctly classifies the generated
  soundtrack as a re-synthesis, which is exactly what the production flow needs.
  (Edge case noted: a fully-generated track reports `diverge_at_song` slightly negative —
  the divergence starts at the beginning of the take; the cut-point fields are null because
  there is no synced prefix to cut from.)
- **B.3**: stills provider (FLUX.1 + Qwen-Image 2.1 for plates) — same submit-poll pattern,
  different workflow builder.
- **B.4**: music provider (YuE2-3B text-to-music / cover) — same pattern.
- **B.5**: GPU profile + time/VRAM gate hardening (nvidia-smi preflight, refusal when busy).

## Open decisions

- ComfyUI lifecycle: does the provider start/stop ComfyUI, or assume it's running? (Current:
  assume running; the n8n workflow also assumes it. A `slop gen comfy start/stop` command is a
  possible refinement.)
- `length` mapping: exact frames-per-second (H3 renders at 24 fps per the smoke test) and the
  124-frame minimum padding rule.
- Whether `local` clips skip the tunnel entirely (yes — local reads files from disk).
