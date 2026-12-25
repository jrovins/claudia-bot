# Local Render — the `Local-Claudia` branch

A **fully local, $0 end-to-end pipeline**: the song (YuE2-3B), every still (Qwen-Image / FLUX) and every sung clip
(H3 Ref2VA) are generated on the owner's own GPUs through a local ComfyUI — no OpenRouter, Higgsfield, Suno, or
Midjourney needed. The remote providers all still work; `local` is an additional choice, not a replacement.

This branch was proven end-to-end on the `studio-test-1` project (a 152 s Claudia music video, "Release Notes"):
52 storyboard shots, 50 plates, 18 clips, master encoded and verified.

## Read this first

- **`docs/97-local-gpu.md`** — the single authoritative reference: what is local, the provider seam, the GPU
  hand-off, the measured VRAM/time profile, GPU selection, constraints, and licences.
- Per-stage how-tos: `docs/10-song.md` § Local song (YuE2), `docs/51-plates-api.md` § Local stills (Qwen/FLUX),
  `docs/60-clips.md` §6.6 (H3 clips).
- Setup: `docs/96-setup-and-hardware.md` § Local GPU stack. Failures: `docs/99-failures.md` § Local GPU / Ollama
  hand-off.

## What the branch adds

- `slop/gen/comfyui.py` — the local provider core: ComfyUI HTTP client, the H3 Ref2VA graph, and the
  Ollama↔ComfyUI GPU hand-off.
- `slop/gen/yue2.py` — local music (YuE2-3B). `slop gen song --local`.
- `slop/gen/stills.py` — local stills (Qwen-Image 2.1 / FLUX.1). `slop gen image --local`.
- `slop/gen/clips.py` — `local` as a clip provider. `slop clip submit/poll --provider local`.
- `slop/gpu/config.py` — single source of truth for which GPUs local renders use.
- `slop/audio/whisper.py` — local faster-whisper fallback (no OpenRouter key).
- `slop/board/plates.py` — model-aware prompt-length warning + the `lead.local` canon override.
- `n8n/` — an optional n8n Queue-Mode stack + an Ollama update script.
- `tools/` — GPU profiling, phase-0 prep, and local smoke tests.

The machine-specific install record and the phase-by-phase design notes live in the
`local-render/` directory (beside this file, in this repo): the overview docs at its top, the
lesser design docs in `local-render/tldr/`.
