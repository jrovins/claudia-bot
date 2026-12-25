# Phase B.3 — Local Music Provider (YuE2-3B) — Design & Implementation
> Official: `../docs/10-song.md` § Local song (YuE2) + `../docs/97-local-gpu.md`.


Status: **DONE + CONFIRMED end-to-end** (2026-12-13). Code in `claudia-bot/slop/gen/yue2.py`
+ CLI wiring in `slop/gen/cli.py` (`slop gen song --local`). First end-to-end render
**PASSED**: 30 s song rendered in **76 s** (cold ComfyUI start included), 48 kHz stereo
FLAC + 44.1 kHz master WAV. Several lifecycle bugs found during the test runs were fixed
the same day — see §6.

## 1. What it is

A local music-generation provider behind the existing `slop gen song` command, using
**YuE2-3B** (m-a-p, 3.58 B params) through the local ComfyUI HTTP API — the same
submit-then-poll pattern as the H3 video provider (B.1), $0 cost (time on the A4000s
only). The existing Lyria/OpenRouter path stays as the remote fallback.

YuE2 generates a full song (vocals + instruments) from a **style** description and
**lyrics** (with `[Verse]`/`[Chorus]`/`[Bridge]`/`[Outro]` tags). It first plans an
editable **ABC score** (melody + chords) autoregressively, then renders 48 kHz stereo
audio through a diffusion step. Weights: **CC BY-NC 4.0 + creator permission** (fine for
personal/creator use incl. monetizing your songs; commercial product use needs a license
from the team).

## 2. Architecture — YuE2 is NOT H3

YuE2 uses a different node family than H3 (verified against ComfyUI 0.46.0's native
`comfy_extras/nodes_yue2.py` + the official Comfy-Org "Music Cover (YuE2)" workflow
template):

```
CheckpointLoaderSimple (yue2_3b_int8_convrot.safetensors)
  ├── MODEL ──────────────► KSampler
  ├── CLIP (the 3B model IS its own autoregressive text encoder)
  │        └──────────────► YuE2GenerateMusic (style, lyrics, [abc] -> conditioning + seconds)
  └── VAE ─────────────────► VAEDecodeAudio
EmptyYuE2LatentAudio (seconds) ─► KSampler (latent_image)
ConditioningZeroOut ───────────► KSampler (negative)
KSampler ─► VAEDecodeAudio ─► SaveAudioAdvanced (flac)
```

Cover mode adds: `LoadAudio` (reference song) + `AudioEncoderLoader`
(sheetsage2_bf16.safetensors) + `SheetSage2AudioToABC` (melody) -> the `abc` input of
`YuE2GenerateMusic` (mode `melody`). Original mode: no reference, mode `full`.

KSampler settings from the official template: `steps 32, cfg 1.0, dpm_2, sgm_uniform,
denoise 1.0`. `YuE2GenerateMusic` defaults: `temperature 1.0, top_p 0.95, top_k 100,
repetition_penalty 1.2`.

## 3. Models (all on disk, symlinked)

| file | location | size |
|---|---|---|
| `yue2_3b_int8_convrot.safetensors` | `/srv/models/comfy/YuE2/checkpoints/` → `~/ComfyUI/models/checkpoints/` | 3.96 GB |
| `sheetsage2_bf16.safetensors` | `/srv/models/comfy/YuE2/audio_encoders/` → `~/ComfyUI/models/audio_encoders/` | 1.39 GB |

Source: `Comfy-Org/YuE2` on Hugging Face (the ComfyUI-native INT8 ConvRot checkpoint —
the bf16 one is 7.8 GB and not needed). No separate text-encoder file exists: the
checkpoint is the text encoder (unlike H3, which needs a separate Qwen3-VL CLIP file).

## 4. Implementation

### `slop/gen/yue2.py` (new module)
- `build_workflow(style, lyrics, seconds, seed, ref_audio=None, prefix)` — the node graph
  above; cover mode adds the SheetSage2 chain and flips `mode` to `melody`.
- `generate(pdir, *, style, lyrics, seconds, ref, seed, yes, as_song)` — the full flow:
  stage reference (cover) → `comfyui.teardown()` → `comfyui.handoff()` →
  `comfyui.ensure_running()` → `POST /prompt` → `comfyui.poll_wait` (7200 s) →
  `comfyui.download_output` → `song.to_master` (44.1 kHz stereo WAV, the project's
  `audio/song.wav` master). Records `$0` cost; `est_min` is a placeholder until B.5
  profiles the machine.
- Reuses the H3 provider's lifecycle (`comfyui.teardown/handoff/ensure_running/
  poll_wait/download_output`) — one source of truth for GPU hand-off.

### `slop/gen/cli.py` (wiring)
- `slop gen song --local [--seconds N] [--ref FILE] [--seed N] [--as-song] --yes`
- Prompt format: **style first, then a `Lyrics:` line, then the lyrics** —
  `_split_style_lyrics()` splits on the marker (case-insensitive, own line). Without the
  marker the whole prompt is the style (instrumental).
- The Lyria path is unchanged (add, don't rewrite).

## 5. Testing

### `tools/test_yue2_local.py` (module-level end-to-end) — **PASSED 2026-12-13**
Drives `yue2.generate` with a synthetic 30 s original song (style + 8 lines of lyrics),
no full slop project needed. Prints render time, ffprobe of the flac + master wav, and
`PASS`. Result: rendered in 76 s (cold), flac 30.00 s / 48 kHz / stereo, master wav
30.00 s / 44.1 kHz / stereo. Run:

```bash
cd claudia-bot
~/.claudia/venv/bin/python tools/test_yue2_local.py
```

**Run it from a terminal / in the background, NOT inline in the orchestrator session** —
the provider stops the loaded Ollama model and waits for the A4000s; any model request
from the active session would reload it mid-render and OOM the render (same constraint
as B.1).

### Workflow validation (no GPU needed)
`/tmp/validate_yue2.py` imports the real ComfyUI node classes and checks every node id +
input name in `build_workflow` against the actual schemas (both original and cover
modes). Result: **ALL NODES + INPUTS VALID** (after fixing `AudioEncoderLoader`'s input
name: `audio_encoder_name`, not `encoder_name`).

## 6. Bugs found during the test runs (2026-12-13) — all fixed + committed

1. **`teardown()` waited for the A4000s to be fully free — but that's `handoff()`'s
   job.** With the orchestrator model loaded (always, while the session is active),
   teardown timed out after 600 s before the render even started. Fix: teardown now
   waits only for **ComfyUI's own allocations** to go (no non-`llama-server` compute
   apps on the 16 GB cards, via `nvidia-smi --query-compute-apps`); handoff keeps
   waiting for full freedom.
2. **`AudioEncoderLoader` input name** — `audio_encoder_name` (caught by the schema
   validator, §5).
3. **`ConditioningZeroOut` needs a `conditioning` input** — in the official template it
   is fed from `YuE2GenerateMusic` (it zeros the positive conditioning to make the
   negative). An empty input is a 400 `required_input_missing` validation error.
4. **`download_output` hardcoded the H3 SaveVideo node id (15)** — YuE2 saves on node
   10. Fix: `download_output` now scans all nodes' outputs for a file when the
   preferred save node produced nothing (works for any provider).
5. **`poll_wait()` tore ComfyUI down before the caller downloaded the output** — the
   file is fetched over HTTP from the running process, so the download hit a dead
   server (Connection refused). Fix: `poll_wait` just returns the entry; the caller
   does poll → **download → teardown** (both the YuE2 provider and the clips.py local
   poll branch; the error branch tears down too).

## 7. Measured (2026-12-13)

- **30 s original song: 76 s wall clock** (cold — includes ComfyUI start, model load,
  and the Ollama hand-off wait). The render itself is far faster than an H3 clip
  (~12 min): YuE2 is autoregressive (ABC + codec tokens) then 32 diffusion steps on a
  30 s latent.
- **VRAM**: fit comfortably on the A4000s with no MultiStream — the INT8 checkpoint
  (3.96 GB) + SheetSage2 (1.39 GB) load without issue. (Exact per-card split to be
  profiled in B.5.)
- Output: 48 kHz stereo FLAC (ComfyUI native) → 44.1 kHz stereo WAV master
  (`song.to_master`), matching the project's audio master format.

## 8. Open items

- **Time/VRAM profile** (B.5): replace the placeholder `EST_MIN` (currently 3 min clip /
  12 min full) with measured figures — 76 s cold for 30 s suggests ~2–3 min for a full
  song.
- **Cover mode** is implemented (SheetSage2 chain) but not yet tested with a real
  reference song.
- **Full-song render** (3–5 min): not yet tested; the `max_duration` cap is 900 s and
  `EmptyYuE2LatentAudio` accepts up to 1000 s, so it should work — VRAM/time to be
  confirmed in B.5.
