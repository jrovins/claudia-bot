# H3 Smoke Test — Detailed Instructions (API)
> Official: `../docs/97-local-gpu.md`.


First end-to-end local H3 run: 5 s Ref2VA clip on both A4000s via the ComfyUI HTTP API.
Companions: `smoke_h3_workflow.json` (the workflow), `h3_smoke.py` (submit/poll/download),
`../installation-notes.md` (what's installed), `docs/design-implementation/model-management.md` (GPU hand-off).

## 0. What this proves

- The H3 pruned INT8 Ref2VA DiT (19.5 GiB) loads and runs with VRAM streaming + 80 GB RAM offload
  on the two 16 GB A4000s (no `--disable-dynamic-vram`).
- The ComfyUI-H3-MultiStream node splits the DiT across both cards.
- The full submit → poll → download API loop works (this is exactly what the n8n workflow will do).
- Audio + video decode and mux into one MP4.

## 1. Inputs (already staged in `~/ComfyUI/input/`)

| File | What it is | Status |
|---|---|---|
| `claudia_ref.png` | Reference still (the `<Picture 1>` identity) | **Placeholder** — a copy of ComfyUI's `example.png`. Replace with a real character still for a meaningful identity check; any image validates the pipeline. |
| `song_window.wav` | Reference audio (the `<Audio 1>` the character sings) | **Generated** — 5 s stereo tone (440/554 Hz) at 44.1 kHz. Validates the pipeline; replace with a real vocal window for a lip-sync check. |

To use your own files: drop them in `~/ComfyUI/input/` and either rename to the two names above
or edit the `claudia_ref.png` / `song_window.wav` strings in `smoke_h3_workflow.json` (nodes 5 and 6).

## 2. Pre-flight (both A4000s must be free)

```bash
ollama stop qwen3.8-mtp-draft3          # frees both A4000s (interrupts the current agent session's model)
nvidia-smi                              # both A4000s should show ~0 MiB used
free -h                                 # want ~55+ GiB available RAM
```

## 3. Start ComfyUI

```bash
cd ~/ComfyUI
venv/bin/python main.py --listen 127.0.0.1 --port 8188
```
Wait for "To see the UI, open: http://127.0.0.1:8188". Keep this terminal open; watch its console
for progress and errors during the run.

## 4. Run the smoke test

```bash
python3 ~/AI/projects/Cluadia/h3_smoke.py
```

What it does:
1. `POST /prompt` with `smoke_h3_workflow.json` (+ `extra_data.preview_method: latent2rgb` —
   required for API submissions, avoids the `aimdo memory compile error`).
2. Polls `GET /history/<prompt_id>` every 10 s, printing elapsed seconds.
3. On completion, downloads every saved file (the MP4) to `~/AI/projects/Cluadia/research/`.

Expected duration: **~20+ minutes** for the 124-frame clip (v3 research baseline: ~20+ min per
15 s clip on a single 16 GB card; MultiStream should beat that on two cards).

## 5. Watch during the run

- ComfyUI console: step progress, any VRAM/RAM warnings.
- `nvidia-smi -l 5` in a second terminal: both A4000s should show oscillating VRAM (weights
  streaming) — not a flat 16 GB, not 0.
- `free -h`: RAM should climb (weight cache ~18.5 GB pinned + offloaded weights) but stay well
  under 80 GB.

## 6. Pass criteria

1. **No crash / OOM** — the run completes and the script prints `done in Ns`.
2. **MP4 in `research/`** — `claudia/smoke_h3_*.mp4`, ~5 s long, with both video and audio tracks
   (`ffprobe` to confirm: two streams, one video one audio).
3. **Both GPUs used** — the ComfyUI log shows the MultiStream split (two ranks), and `nvidia-smi`
   showed both A4000s active.
4. **RAM headroom** — peak RAM < 80 GB.
5. (Only if you used a real still) the reference person is recognizable in the output.

## 7. If it fails

- **Validation error on submit** — the script prints the field errors; fix `smoke_h3_workflow.json`
  (node ids/inputs) and re-run.
- **`aimdo memory compile error`** — confirm `extra_data.preview_method: latent2rgb` is present
  (it is, in `h3_smoke.py`).
- **OOM on a card** — confirm the loaded DiT is the pruned INT8 ConvRot (19.5 GiB), not BF16
  (66 GiB). Check `UNETLoader` input in the workflow.
- **Crash on the second sampling step** — you have `vram_block_cache` on; it must be `false`
  (it is, in the workflow).
- **`unsupported dit patches`** — only if per-block patches were added; not in this workflow.
- **Stuck / no progress** — check the ComfyUI console; if it's loading the text encoder, that's the
  25 GiB INT8 encoder streaming from disk (slow the first time).

## 8. After the run

- Stop ComfyUI: `kill` the process (or Ctrl-C in its terminal).
- The next Ollama request auto-reloads `qwen3.8-mtp-draft3` — no manual start.
- Record the result (duration, VRAM/RAM peaks, output quality) in `../installation-notes.md` §5,
  flipping the smoke-test row from PENDING to done.

## 9. Workflow parameters (for tuning later)

In `smoke_h3_workflow.json`:
- `length` (node 8): 124 frames ≈ 5 s at 24 fps; trained range 124–362.
- `width`/`height` (node 8): 1344×768; step 32.
- `steps`/`cfg` (nodes 10/11): 8 steps, CFG 1 (H3 is CFG-distilled; more steps = slower, not better).
- `sampler_name`: `euler`.
- `ref_image_size` (node 8): `match` (fast); `max` = better identity, several times slower.
- `H3MultiStream` (node 7): `second_gpu: -1` auto, `exchange: host`, `weight_cache: true`
  (~18.5 GB pinned RAM), `vram_block_cache: false`, `sparse_attention: false` (A4000 has no sparse
  attention anyway).
