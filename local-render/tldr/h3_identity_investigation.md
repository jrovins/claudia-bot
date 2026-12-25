# H3 identity / prompt-following investigation
> Official: `../docs/60-clips.md` §6.6 (H3 identity/anchors).


**Date:** 2026-12-16 · **Trigger:** first-clip master — the H3 renders do not follow the plates:
complexion too dark, hair not black / too long, wrong hairdo, no orange streak, no star clip.
The sung clips' gaps (filled by plate stills) were also large, worsening the effect.

## 1. Measured drift (quantified, 2026-12-16)

Face-region NCC of rendered frames vs their start plate (1 = identical, true identity match > ~0.8):

| clip / take | frame 25% | frame 50% | frame 75% |
|---|---|---|---|
| c02a take 1 (best sync) | 0.364 | 0.291 | 0.287 |
| c02a take 3 | 0.126 | 0.014 | 0.094 |
| c02b take 2 (best sync) | 0.596 | 0.599 | 0.450 |

The face is being **regenerated, not preserved** — consistent with the user's visual verdict.
Whole-frame NCC is even lower (0.11–0.31): framing/background also drift.

## 2. This is a KNOWN, UNRESOLVED upstream issue

- **MiniMax-AI/MiniMax-H3 issue #84** — "Ref2VA: Significant Reference-Fidelity Regression in Local
  ComfyUI" (open, Sep 2026). Major reference elements (geometry, proportions, details, identity)
  are "substantially reinterpreted or changed" locally, while **the same workflow through a cloud
  runner (RunningHub) adheres much better**. Divergence appears during sampling, not VAE decode.
- **Comfy-Org/ComfyUI issue #16589** — same symptom, same reporter, open. Custom nodes ruled out.
- One user reports **removing `--fast fp16_accumulation`** from the ComfyUI startup command
  "got a lot better". **We do not pass `--fast`** (`comfyui.py` launches `main.py --listen
  127.0.0.1 --port 8188` only), so fp16 accumulation is already OFF in our setup — that specific
  suspect does not apply to us, but it confirms the issue is about the local inference path.
- No maintainer has identified a root cause as of 2026-12-16.

Our stack matches the issue reporter's precision class: DiT `minimax_h3_ref2va_pruned_int8_convrot`
(21 GB int8), text encoder `qwen3vl_32b int8`, video VAE fp16, ComfyUI 0.48.0 (theirs 0.37.2).

**Implication:** the poor plate-following is very likely the known local-ComfyUI Ref2VA fidelity
regression, not (only) our prompt. The cloud/API route adheres better per the issue.

## 3. Tuning surface available in our ComfyUI 0.48 (all currently UNUSED)

The node file `comfy_extras/nodes_minimax_h3.py` exposes:

1. **FL2VA — `MiniMaxH3ImageToVideo`** with `first_frame` / `last_frame`:
   pins the plate as the **literal first frame** ("geometry anchor: plain stretch to canvas").
   The first frame IS the plate; drift starts from frame 2. Strongest single-frame anchor.
   Trade-off: the opening composition is fixed to the plate (which is what we want — the plate
   is the designed shot).
2. **`MiniMaxH3AddGuide`** — anchors an image (or clip+soundtrack) at **any frame index**
   (`frame_idx`, negatives from the end); chain several to anchor multiple frames.
   Can be combined with Ref2VA (it takes its `positive`/`latent` from the Ref2VA node).
3. **Ref2VA knobs** (`MiniMaxH3ReferenceToVideo`):
   - up to **9 reference images** (we use 1) — e.g. plate + a face close-up crop of the plate;
   - `ref_image_size: "max"` (2048 px short edge, "best identity fidelity") — **no effect at our
     resolution**: both "match" and "max" compute scale 1.0 for a 1344×768 plate at 1344×768 output;
   - reference tokens ride through every sampling step (strong anchor in principle).
4. **Prompt identity text** — our clip prompts contain **zero identity description** (all
   lip-sync instructions). The community prompt guides (RunDiffusion, Virse) recommend:
   - state each reference's role, then **lock the immutable details in text**: "face, hairstyle,
     wardrobe … cannot change";
   - a character/identity reference sheet (front + 3/4 views) as the reference image;
   - keep the prompt a compact production brief (timeline of actions), not a wall of text.
5. **Sampler settings** — KSampler is fixed at steps 8, cfg 1.0 (H3 is a CFG-1 model, so cfg is
   not a real knob; steps 8 is the trained default — raising steps is untested territory).

## 4. Options

| Option | What it is | Effort | Expectation |
|---|---|---|---|
| **A. FL2VA first-frame pin** | plate = literal frame 0; same prompt | low (workflow swap) | frame 0 exact; identity much stronger throughout; composition locked to plate |
| **B. Identity prompt text** | add canon face/hair/streak/clip text + "preserve <Picture 1>'s face exactly" | trivial | partial — text alone "rarely solves" per guides, but cheap to test |
| **C. Ref2VA + AddGuide mid-clip anchors** | plate anchored at frame 0 AND ~62 (chained) | medium | stronger mid-clip identity than Ref2VA alone |
| **D. Multiple refs (plate + face crop)** | 2 reference images | low | sharper face per guides |
| **E. H3 via API (RunningHub / MiniMax)** | same model, cloud inference | account + API wiring | issue #84 reports markedly better adherence; US-local-license issue does NOT apply to the API route (clean per earlier research); cost per clip |
| **F. Different video model** | e.g. Seedance 2.5 (already the API default in the repo), Kling, Veo | high (new provider + workflow) | unknown identity fidelity; loses H3's audio-native generation (lip-sync to the song window) |

## 5. Proposed test battery (GPU, ~13 min/render, quiet launch)

Same clip (c02a, plate p007#10, same seed 42, same prompt base) rendered 4 ways:

1. **baseline** — current Ref2VA workflow (reproduce the drift, face-NCC reference)
2. **FL2VA** — `MiniMaxH3ImageToVideo`, plate as `first_frame`
3. **Ref2VA + identity prompt** — baseline + canon identity text
4. **Ref2VA + AddGuide(0) + AddGuide(62)** — double-anchored

Metric: face-region NCC vs plate at frames 1/24/48/96/124 (script `tools/test_h3_identity.py`,
reuses `slop/gen/comfyui.py` handoff/teardown; submits raw workflow JSON via the API).
Decision rule: if FL2VA holds face-NCC > ~0.7 at frame 48+ and looks right, adopt FL2VA for the
clip pipeline (with per-plate first frames); if nothing local beats ~0.5, escalate to option E
(H3 API) before considering a different model.

## 5a. TEST RESULTS (2026-12-16, battery run pid 3904072)

Same clip (c02a, plate p007#10, seed 42, 124 frames) rendered 4 ways. Face-region NCC vs the
start plate at frames 1/24/48/96/123:

| variant | f1 | f24 | f48 | f96 | f123 |
|---|---|---|---|---|---|
| baseline (current Ref2VA) | 0.275 | 0.296 | 0.250 | 0.278 | 0.218 |
| FL2VA (plate = frame 0) | **0.998** | 0.552 | 0.570 | 0.509 | 0.680 |
| identity text | 0.289 | 0.481 | 0.491 | 0.402 | 0.454 |
| **double anchor (plate @ f0 + f62)** | **0.998** | 0.699 | **0.975** | 0.627 | 0.648 |

**Verdict:** double-anchoring (Ref2VA + `AddGuide` plate at frame 0 AND frame 62) holds identity
best across the whole clip (0.63–0.98 vs 0.22–0.30 baseline, 2–3× better). FL2VA is a solid
second (frame 0 exact, ~0.51–0.68 after). Identity text alone barely helps (0.29–0.49) — confirms
the guides: text alone rarely fixes reference fidelity.

Artifacts: `~/slop/projects/first-clip/review/h3_identity_compare.jpg` (5-row visual sheet),
`review/h3_identity_report.json`, MP4s in `/tmp/h3_identity/`, script `tools/test_h3_identity.py`.

**Next:** adopt the double-anchor (or FL2VA) wiring in `slop/gen/comfyui.py build_workflow`,
re-render the sung clips, re-measure sync + identity, then re-evaluate the gap/cover problem.
NCC measures structure, not fine details (streak/clip/complexion) — owner visual check on the
compare sheet is the real gate.

## 5b. TAG-CONVERSION TEST (2026-12-16)

Question: does the clip prompt's OpenRouter-style `@Image1` / `@Audio1` syntax hurt prompt
following, vs H3's native `<Picture 1>` / `<Audio 1>` (the labels the tokenizer emits)?

**Implementation:** `slop/gen/comfyui.py` — `h3_prompt_tags()` converts `@ImageN`/`@VideoN`
→ `<Picture i>` (first-appearance order) and `@AudioN` → `<Audio N>`; `build_workflow`
applies it to every local H3 prompt. Unit-tested. KEPT regardless of the test result: the
native tags are the documented H3 syntax (node docstring), so the local path should use them.

**Result** (same clip c02a, plate p007#10, seed 42, face-NCC vs plate):

| variant | f1 | f24 | f48 | f96 | f123 |
|---|---|---|---|---|---|
| baseline (@tags) | 0.275 | 0.296 | 0.250 | 0.278 | 0.218 |
| tagtest (<Picture> tags) | 0.206 | 0.190 | 0.189 | 0.275 | 0.178 |

**Verdict: no improvement** (slightly lower, same seed, prompt text is the only change).
The prompt tags are NOT the identity lever — the reference latent anchoring is
(double-anchor / FL2VA). Tag conversion stays in the code for correctness, but the fix is
the anchoring.

NOTE: first tagtest attempt OOM'd (`VRAM grow failed`) because the agent ran LLM turns
mid-render (orchestrator reloaded onto the A4000s). Re-run with launch-and-end-turn
succeeded in 720 s.

## 5c. PRODUCTION ADOPTION + RE-RENDER (2026-12-16)

Double-anchor wired into `slop/gen/comfyui.py build_workflow` (nodes 17/18: AddGuide plate at
frame 0 and frame length//2, chained into the KSampler positive). `h3_prompt_tags()` also in
production (local H3 uses <Picture 1>/<Audio 1>). All four clips re-rendered:

| clip | new take | face-NCC vs plate (f1/24/48/96/123) | edit uses |
|---|---|---|---|
| c01a | take 4 | 0.996 / 0.958 / 0.992 / 0.033 / 0.218 | frames 1..~49 (cut 2.07 s) |
| c01b | take 2 | 0.998 / 0.974 / 0.987 / 0.470 / 0.349 | frames 6..~63 (cut 2.61 s) |
| c02a | take 5 | 0.998 / 0.861 / 0.993 / 0.194 / 0.164 | frames 14..~51 (cut 21.46 s song) |
| c02b | take 3 | 0.998 / 0.984 / 0.997 / 0.600 / 0.454 | frames 1..~63 (cut 28.46 s song) |

Identity holds 0.86–0.998 through the anchored first half (the edit cuts each clip at its
divergence point, inside the anchored region); the unused tail drifts (0.03–0.60). c01a's first
re-render OOM'd (agent LLM turn mid-render reloaded the orchestrator); clean re-run succeeded.

Master re-rendered: out/master.mp4 (22.8 MB, 720 frames, 30 s), lyric gate 21/21, flash PASS,
history PASS. EDL uses c01a-t4, c01b-t2, c02a-t5, c02b-t3.

## 6. Gap problem (secondary)

The large plate-fill gaps came from the best synced take only covering ~0.5–0.9 s of its sung
span. Better identity anchoring (FL2VA) should also improve sync coverage; additionally
`clip cover` can fill residual gaps with designed cover clips. Re-evaluate after the identity fix.
