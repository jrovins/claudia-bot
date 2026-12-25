# Local stills reference images (identity anchors) — design
> Official: `../docs/51-plates-api.md` § Local stills (references).


**Status:** IMPLEMENTED (2026-12-14). Companion to
`phase_b4_stills_provider.md` (single-plate local stills) and
`phase_d_local_plate_batch.md` (the local plate batch).

**Goal.** Wire reference images into the local stills path so a plate can be
anchored to an approved image of the lead (her face) or a scene — keeping
identity consistent across plates without re-describing it in text every time.

## What the installed ComfyUI actually supports (verified 2026-12-14)

### Qwen-Image 2.1 Turbo — YES, native (up to 16 refs)

The `TextEncodeQwenImage21` node (ComfyUI 0.46.0, `comfy_extras/nodes_qwen.py`)
has an autogrow `images` input: `image`, `image_1`, … `image_15` (16 total).
Each reference is:

- resized to ~`resolution`×`resolution` (the node's `resolution` input, default
  1024; 0 keeps each at its own size), rounded to a multiple of 32, aspect
  preserved;
- seen by the **text encoder** (the qwen3vl-8b vision tower) AND spliced into
  the sequence as **VAE latents** (encoded with the qwen VAE).

So the model genuinely *looks at* the reference images — this is the
identity-anchor mechanism. The node also emits a `latent` output ("empty latent
on the first reference image's size"), which is for *editing* (preserving the
ref's composition). For *generation with an identity anchor* we do NOT use that
latent — we keep our own `EmptyLatentImage` at the plate's requested dims (the
current workflow's node 13) and simply leave the encoder's latent output
unconnected.

**Workflow change (Qwen, with refs):** add the reference `LoadImage` nodes and
wire their `IMAGE` outputs into the `TextEncodeQwenImage21` `images` inputs
(`image` for the first, `image_1` for the second, …). Everything else in the
current Qwen graph (Cache, CFGGuider, KSamplerSelect, ManualSigmas,
RandomNoise, EmptyLatentImage@plate-dims, SamplerCustomAdvanced, VAEDecode,
SaveImage) stays unchanged. No new model weights — the vision tower and VAE are
already loaded.

### FLUX.1 dev — NO (in our setup)

FLUX.1 dev is a text-to-image model. Its `CLIPTextEncode` takes no images, and
the standard FLUX graph has no image input. The `FluxKontextImageScale` /
`FluxKontextMultiReferenceLatentMethod` nodes in `comfy_extras/nodes_flux.py`
are for the **FLUX.1 Kontext** editing model — a different model we do not have.
No IP-Adapter or similar node is installed.

**Consequence:** reference images are **Qwen-only** in the current local setup.
Since 2026-12-15 Qwen is the *default* stills model, refs apply to the default
path (FLUX, when used explicitly, stays text-canon). Options for FLUX refs
(future, not v1):

- **FLUX.1 Kontext** — the editing model with native multi-reference support.
  A separate ~12 GB download + a different workflow. The right long-term fix for
  anchored face plates, but a real chunk of work.
- **IP-Adapter / PuLID** — a ComfyUI custom node that adds an image-embedding
  branch to FLUX. More moving parts, model-specific.
- **Accept text-canon for FLUX faces** (current behavior) — her identity is
  carried by the `lead.canon` text in every prompt. Consistency is good but not
  pixel-locked. Use Qwen refs for the scene plates that include her.

**v1 scope: Qwen refs only.** FLUX stays text-canon. The doc and CLI make the
FLUX limitation explicit rather than silently dropping refs.

## CLI design

### Single plate

```
slop -p first-clip gen image --local --stills-model qwen --plate p006 \
  --prompt "..." \
  --ref p003#2            # her approved face (plate p003, candidate 2)
  --ref scene-ref.jpg     # or an explicit file / URL
  --yes
```

- `--ref` is repeatable, same shape as the API path (`images.py`): a file, an
  `https`/`data:` URL, or `PLATE[:K]` (a plate candidate; no `K` = the plate's
  pick). Reuse `images.resolve_refs()` / the CLI's `_in_ref()` — do not
  re-implement.
- **Qwen:** refs are wired into the `TextEncodeQwenImage21` `images` inputs
  (up to 16; more than 16 is a `SlopError` that names the limit).
- **FLUX:** `--ref` is **refused** with a clear message: "FLUX.1 dev takes no
  reference images in this setup (Qwen does); drop --ref, or use --stills-model
  qwen for an anchored plate." (Today the CLI already refuses `--ref` for
  local stills on both models — this changes it to *accept* refs for Qwen and
  *explain* the refusal for FLUX.)

### Batch (`--jobs --local`)

```
slop -p first-clip gen image --jobs --local --stills-model auto \
  --ref p003#2 --yes
```

- `--ref` is added to every job, like the API `run_jobs` does.
- **Per-model behavior:** Qwen plates receive the refs; FLUX plates **skip**
  them with a per-plate warning ("FLUX takes no refs; rendered text-canon").
  The dry run (no `--yes`) prints which plates get refs and which are
  text-canon, so the user sees the split before spending 30 min.
- `auto` model split is unchanged (lead → FLUX, scene → Qwen). A lead plate
  that the user wants anchored would be forced to Qwen via an explicit
  `--stills-model qwen` for that plate (single-plate form), since FLUX can't
  take the ref.

## `stills.py` changes

- `build_workflow(model, prompt, *, width, height, seed, prefix, refs: list[Path])`:
  - Qwen: if `refs`, add `LoadImage` nodes (ids 20, 21, …) and wire them into
    node 4's `images` inputs (`image`, `image_1`, …). Cap at 16.
  - FLUX: if `refs`, raise `SlopError` (the CLI catches it for the friendly
    message; the guard here is the backstop).
- `generate(pdir, *, model, prompt, ..., refs: list[Path] | None)`:
  - pass `refs` to `build_workflow`; record `refs` (relative paths) in the
    sidecar JSON.
- `generate_jobs(...)`: thread `refs` through; per-plate FLUX-skip + warning.

## Test script

`tools/test_stills_refs.py` (module-level, run from a terminal, NOT inline in
the orchestrator session — same render constraint):

1. Qwen with one ref (a generated FLUX plate as the ref): render, assert the
   output PNG exists and the sidecar records the ref.
2. Qwen with 17 refs: assert the `SlopError` names the 16 limit.
3. FLUX with one ref: assert the `SlopError` (no refs for FLUX).

## Out of scope (v1)

- **FLUX reference images** (needs Kontext or IP-Adapter — see above).
- **Per-job refs in the jobs file** (the API path supports a job's own `refs`;
  v1 local takes only the batch-level `--ref`).
- **The encoder's `latent` output** (editing mode) — v1 is generation-with-anchor
  only, always at the plate's requested dims.

## Files touched (when implemented)

- `slop/gen/stills.py` — `build_workflow` (+`refs`), `generate` (+`refs`),
  `generate_jobs` (+`refs`, FLUX-skip).
- `slop/gen/cli.py` — `cmd_image`: accept `--ref` for local Qwen, refuse with a
  message for local FLUX; thread into `generate` / `generate_jobs`.
- `tools/test_stills_refs.py` — new.
- `docs/design-implementation/phase_d_local_walkthrough.md` — step 6: the anchored-plate example.

## Outcome (2026-12-14)

Implemented as designed (Qwen refs; FLUX refusal; batch threading):

- `slop/gen/stills.py` — `build_workflow(..., refs)` (Qwen: `LoadImage` nodes 20+
  wired into the encoder's `images` autogrow input, cap 16; FLUX: `SlopError`),
  `_stage_refs()` (copies refs into ComfyUI's input dir), `generate(..., refs)`
  (sidecar records the refs), `generate_jobs(..., refs)` (Qwen plates get refs;
  FLUX plates skip with a per-plate warning; dry run shows the split).
- `slop/gen/cli.py` — `--ref` accepted for local Qwen (single plate + `--jobs`
  batch); refused with an explanatory message for local FLUX.
- `tools/test_stills_refs.py` — new (one Qwen+ref render, FLUX-ref refusal,
  16/17-ref cap, workflow shape check).
- Verified: dry run on first-clip shows the flux/qwen ref split; FLUX+ref
  refuses; Qwen+ref passes the model check to the `--yes` gate; 62 targeted
  tests pass (test_gen_images, test_gpu_config, test_board_plates,
  test_gen_clips, test_release).

Remaining: the first real Qwen+ref render (terminal, `tools/test_stills_refs.py`
or a single-plate `gen image --local --stills-model qwen --ref ... --yes`).
