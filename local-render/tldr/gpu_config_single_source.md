# Implementation Note — Single Source of Truth for GPU Configuration
> Official: `../docs/97-local-gpu.md` § GPU selection + `../docs/96-setup-and-hardware.md` § Local GPU stack.


**Date:** 2026-12-13
**Status:** IMPLEMENTED (2026-12-13). `slop/gpu/config.py` + `comfyui.py` wired to it; `tests/test_gpu_config.py` (6 tests).
**Trigger:** the Quadro K1200 dropped off the proprietary driver (620 open module doesn't
support Kepler), so the A4000s moved from nvidia-smi indices 1-2 to 0-1. That required
touching the Ollama systemd override (`CUDA_VISIBLE_DEVICES=0,1`) and making
`comfyui.py`'s router check index-agnostic. The machine's GPU layout is now expressed in
several places; this note consolidates it.

## 1. Current state — where GPU location info lives today

| place | what it says | kind |
|---|---|---|
| Ollama systemd override (`/etc/systemd/system/ollama.service.d/override.conf`) | `CUDA_VISIBLE_DEVICES=0,1` | machine config (outside the repo) |
| `slop/gen/comfyui.py` `_gpu_busy()` / `_foreign_gpu_apps()` | "16 GB cards" = `memory.total >= 16000` | **hardcoded size heuristic** |
| `slop/gen/comfyui.py` `GPU_FREE_MIB = 2000` | free threshold | hardcoded constant |
| `slop/gen/comfyui.py` `_check_ollama_router()` | requires `CUDA_VISIBLE_DEVICES` set (any value) | index-agnostic (already OK) |
| `slop/gpu/worker.py` / `profiles.py` | `CUDA_VISIBLE_DEVICES=<uuid>` per worker | UUID-based (already OK) |
| docs/memories | "A4000s are indices 0-1" | prose (drifts) |

The only real coupling is the **size heuristic** in `comfyui.py`: it assumes "the render
GPUs are exactly the cards with ≥16 GB". That was true with the Quadro present (16 GB
A4000s vs 4 GB K1200) and remains true now (Quadro gone), but it is a hidden assumption.

## 2. Proposed design — one config, read once

**Single source of truth:** a small module `slop/gpu/config.py` (or extend
`slop/gpu/profiles.py`, which already owns GPU discovery for the workers) with:

```python
@dataclass
class GpuConfig:
    render_gpus: list[str]   # nvidia-smi UUIDs (stable across index changes)
    free_mib: int = 2000     # a render GPU counts as free below this
    min_vram_mib: int = 16000  # fallback auto-detect threshold

def load() -> GpuConfig:
    # 1. explicit: SLOP_GPU_UUIDS="uuid1,uuid2" (or SLOP_GPU_INDICES="0,1")
    # 2. else auto-detect: all cards with memory.total >= min_vram_mib
    # 3. cache + expose .uuids, .indices, .names
```

**Resolution order** (simple, no config file):
1. `SLOP_GPU_UUIDS` (or `SLOP_GPU_INDICES`) env var — explicit, wins.
2. Auto-detect by min VRAM (the current heuristic, but now a *named* threshold).

**Why UUIDs, not indices:** nvidia-smi indices change when cards come/go (exactly what
just happened); UUIDs are stable. `nvidia-smi --query-compute-apps` already reports
`gpu_uuid`, and `slop/gpu/` already keys workers by UUID — so the render path would match
the existing convention.

## 3. What would change (small, mechanical)

- `comfyui.py`:
  - `_gpu_busy()` → iterate `load().uuids` (map to indices via one nvidia-smi call) instead
    of the `>= 16000` scan; threshold from `free_mib`.
  - `_foreign_gpu_apps()` → same: "foreign" = compute apps on a render GPU that aren't
    llama-server.
  - `GPU_FREE_MIB` constant → `load().free_mib`.
- `slop/gpu/config.py`: the new module (~40 lines).
- Tests: the existing `test_fixes_gen`/`test_gen_clips` suites cover the lifecycle; add one
  unit test for `load()` (explicit env beats auto-detect; auto-detect picks the 16 GB cards).
- Docs: the "indices 0-1" prose becomes "the render GPUs (see SLOP_GPU_UUIDS /
  auto-detect)" — no index in prose.

**Not touched:** the Ollama systemd override stays machine config (it's not repo code);
the router check stays index-agnostic.

## 4. Effort / risk

- **Effort:** ~1-2 h (module + swap two functions + one test). Low risk: the auto-detect
  path is byte-for-byte the current behavior, so default behavior is unchanged.
- **When it pays off:** any future GPU change (re-adding a card, a different machine, the
  8 GB remote box joining the pool, NVLink/dual-GPU setups) becomes an env var, not a code
  edit + doc sweep.
- **Decision (2026-12-13): implemented now.** The Quadro dropping off (A4000s moving
  1-2 → 0-1) made the coupling concrete; the change was small and low-risk, so it landed
  in the same session. `comfyui.py`'s `_gpu_busy()`/`_foreign_gpu_apps()` now read the
  render GPUs from `gpc.load()` (UUID-keyed); default behavior is unchanged (auto-detect
  picks the ≥16 GB cards). Future GPU changes (the 8 GB box in Phase C, other machines)
  are an env var, not a code edit.
