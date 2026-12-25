# Local plate batch: `gen image --jobs --local` (design)
> Official: `../docs/51-plates-api.md` § Local stills.


**Status:** IMPLEMENTED (2026-12-14). Companion to `phase_b4_stills_provider.md`
(single-plate local stills) and `phase_d_local_walkthrough.md` (step 6).

**Problem.** For a local project, plates are generated one at a time:

```bash
slop -p first-clip gen image --local --stills-model flux --plate p001 --prompt "..." --yes
slop -p first-clip gen image --local --stills-model qwen --plate p006 --prompt "..." --yes
... (7 plates, 7 hand-typed commands)
```

Each `--prompt` is retyped from the board. The API path already has `--jobs`
(`images.run_jobs`), which reads `plates/jobs.json` (written by `plates book`) and
runs every job with one `--yes`, resumable. Locally that flag was a
**footgun**: `gen image --jobs --local` silently ran the **API** batch (the
`--jobs` branch ignored `--local`) and would have spent money. The guard now routes
it to the local batch (below); without `--stills-model` it refuses with a hint.

**Goal.** `gen image --jobs --local --stills-model ...` runs the local batch:
one `--yes`, one plate per render, resumable, $0.

## Data source: `plates/jobs.json`

`plates book` writes one job per plate with everything needed:

| field | used for |
|---|---|
| `plate` | output dir `plates/cands/<plate>/` |
| `prompt` (or `prompt_file`) | the render prompt (already lead-canon-expanded, framing-first) |
| `aspect` (API jobs) / `params` (`--ar 16:9`, local jobs) | dimensions (16:9 → 1344×768); `plan_jobs` parses `--ar` out of `params` when there is no `aspect` key |
| `n` | candidates per plate (2 in the default book) |
| `shots` | (informational) |
| `model` | **ignored** locally (it is the API model `openai/gpt-image-2`) |

`images.load_jobs()` / `images.plan_jobs()` already parse and plan this file
(skip logic, `--only`, `--missing`). Reuse them; do not re-parse.

**Both job kinds live in one file (fixed 2026-12-22).** `plates book` always
rewrites `plates/jobs.json` with **both** the API jobs and the local/MJ jobs
(merged by plate) — previously it only wrote the file when there were API jobs
or an anchor, so an all-local project kept a **stale** jobs.json and local
re-renders picked up old prompts. The runners now filter by `kind`:
`stills.generate_jobs` renders only `kind: "plate"` jobs; the paid batch
(`images.run_jobs`, `codex_image.run_jobs`) bills only jobs **without**
`kind: "plate"`. So a full regen after any board prompt edit is:
`slop plates book --batch bNN` (regenerates jobs.json) →
`slop gen image --local --stills-model qwen --jobs plates/jobs.json --ref refs/lead-ref.jpg --yes`.

**Model-specific lead overrides (`lead.local`, added 2026-12-22).** Qwen-Image
renders the lead differently from Midjourney (softer/younger, for example), so
the local path can carry a canon that does not touch the base one. It lives in
`project.json` → `lead.local` (`canon` and/or `far`):

- Set: `slop lead --local-canon "..." --local-far "..."` · clear: `--local-clear`
  · show base + local side by side: `slop lead` (no flags). Logged in DECISIONS.md.
- `plates book` expands `{lead}`/`{far}` **twice**: the base canon goes into the
  Midjourney paste blocks (`plates/mj/`), the local override goes into
  `plates/jobs.json` (what `stills.generate_jobs` renders). If `lead.local` is
  empty, both are the same.
- Effect: re-book after any `lead.local` change, exactly like a base-canon or
  prompt edit (the re-book rule above).

## Design

### CLI (in `cmd_image`, `slop/gen/cli.py`)

```
slop -p first-clip gen image --jobs --local [--stills-model flux|qwen|auto]
                                  [--only p001,p006] [--missing] [--n N] [--seed S] --yes
```

- `--jobs --local` (no `--stills-model`): **Qwen for every plate** (the default,
  since 2026-12-15).
- `--stills-model flux|qwen`: every plate uses that model.
- `--stills-model auto`: same as the default (Qwen for every plate).
- `--only` / `--missing`: same semantics as the API `--jobs` (plan_jobs already has both).
- `--n N`: overrides each job's `n` (default: the job's own `n`).
- `--seed S`: fixed seed for all plates (default: 42, as `stills.generate` does).
- `--yes`: required (one confirmation for the whole batch).

### Per-plate model choice (`auto`)

**Superseded (2026-12-15):** after A/B testing the first-clip plates, Qwen
followed the detailed canon (streak, 8-point clip, freckles, complexion) far
better than FLUX, so `auto` now resolves to **Qwen for every plate** (the
default). The original lead/scene split (lead → FLUX, scene → Qwen) was the
pre-test design; FLUX remains available as an explicit `--stills-model flux`.
The `_plate_lead()` helper is kept (harmless) but no longer drives the split.

**Batching by model (efficiency):** renders are serial anyway (one ComfyUI
process, hand-off/teardown per render), so ordering does not change total time —
but it does change *model-load* overhead. Plates are grouped by resolved model
(in job order) and the plan is printed so the user sees the grouping.

### Execution loop (in `stills.py`, new `generate_jobs()`)

```
plan  = images.plan_jobs(pdir, jobs, only=..., missing=..., ...)   # reuse
rows  = [r for r in plan if not r["skip"]]
for r in rows (grouped by model):
    w, h = _aspect_dims(r["aspect"])
    stills.generate(pdir, model=r["model"], prompt=images.job_prompt(pdir, r["job"]),
                    width=w, height=h, out_dir=pdir/"plates"/"cands"/r["plate"],
                    seed=seed, yes=True)          # yes=True: already confirmed by the batch --yes
    (n>1: repeat n times, each reserves the next candidate k)
```

- `stills.generate()` already does teardown → handoff → ensure_running → submit →
  poll → download → teardown per plate. The batch is just a loop around it.
- **Resumable:** re-running with `--missing` (or even without it — `reserve()`
  claims the next free `k`, so a re-run adds candidate 3, 4, …) continues where
  it stopped. `--missing` skips plates that already have ≥1 candidate.
- **Failure mid-batch:** the current plate's render errors (ComfyUI 400, poll
  timeout) → the loop stops, ComfyUI is torn down, and the printed tail says
  `next: re-run the same command --missing to continue`. Earlier plates'
  candidates are already on disk.
- **OOM retry (added 2026-12-15):** if a render OOMs mid-run (the orchestrator
  model reloaded onto the A4000s by an LLM turn during the batch), the loop
  catches it, tears down the ComfyUI process, hands off, and retries that
  candidate once on a FRESH process. A CUDA OOM mid-execution corrupts the
  CUDA context, so reusing the same process "succeeds" but produces garbage
  pixels (observed: 3 bad candidates on first-clip, all tied to OOM events).
  Both CUDA OOM strings are caught: `out of memory` and `VRAM grow failed`.
- **The render constraint still applies:** the batch is ~7 × (3–7 min) ≈ 30–45 min
  on the A4000s. It must be launched from a terminal (or `bash()` + end turn),
  not inline in the orchestrator session. The printed tail should say so.

### Output text (mirrors `run_jobs`'s shape)

```
7 job(s), 14 image(s), $0 — time on the A4000s (≈ 30–45 min)
  p001  flux  2 image(s) 1344x768            (lead)
  p003  flux  2 image(s) 1344x768            (lead)
  ...
  p006  qwen  2 image(s) 1344x768
  p009  qwen  2 image(s) 1344x768
next: re-run with --missing to continue if it stops; then slop -p first-clip plates sheet, then plates pick PLATE K …
```

Without `--yes`: print the plan only (like the API dry run), no GPU work.

## Test script

`tools/test_plate_batch.py` — same module-level style as `test_stills_local.py`:

1. build a tiny 2-plate jobs file in `/tmp` (one lead plate, one scene plate)
2. `generate_jobs(..., model="auto", yes=True)` → assert p001 rendered with flux,
   p002 with qwen (sidecar JSON carries `model`)
3. re-run with `missing=True` → assert both skipped
4. ffprobe both outputs (1344×768 PNG)

Run from a terminal, NOT inline in the orchestrator session (same constraint as
every local render).

## Out of scope

- **Reference images** (identity anchors): Qwen supports up to 10 refs natively;
  `stills.py` does not wire `--ref` locally yet (CLI refuses it). The batch
  inherits that limit — no refs in v1.
- **Parallelism:** one ComfyUI process at a time; `--workers` does not apply.
- **Per-plate aspect overrides beyond the job's `aspect`:** the job's aspect wins.

## Files touched (when implemented)

- `slop/gen/stills.py` — new `generate_jobs(pdir, jobs_file, *, model, only, missing, n, seed, yes)`
- `slop/gen/cli.py` — `cmd_image`: route `--jobs --local` to `stills.generate_jobs`
  (replacing the guard added 2026-12-14); `--stills-model` gains `auto`
- `tools/test_plate_batch.py` — new
- `docs/design-implementation/phase_d_local_walkthrough.md` — step 6: the batch command replaces the
  7 one-at-a-time examples (the single-plate form stays as the fallback/repair path)

## Outcome (2026-12-14)

Implemented as designed:

- `slop/gen/stills.py` — `generate_jobs()` + `_plate_lead()` + `_aspect_dims()` /
  `ASPECT_DIMS`.
- `slop/gen/cli.py` — `cmd_image` routes `--jobs --local` to `stills.generate_jobs`;
  `--stills-model` gained `auto`; `--n` allowed for local batches (overrides each
  job's n); `--quality` refused locally.
- Dry-run verified on first-clip: 7 jobs → 5 flux (lead p001/p003/p004/p005/p007) +
  2 qwen (scene p006/p009), 14 images, grouped flux-then-qwen.
- Targeted tests: 48 passed (test_gen_images, test_gpu_config, test_board_plates,
  test_gen_clips).

Remaining: the first real batch render (the ~30–45 min GPU run on first-clip) and
`tools/test_plate_batch.py` (module-level, run from a terminal).
