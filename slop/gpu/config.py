"""Render-GPU configuration — the single source of truth for WHICH GPUs local renders
use (the render GPUs on this machine — any combination of cards, any sizes/count).

Resolution order (simple, no config file):
  1. SLOP_GPU_UUIDS="uuid1,uuid2"   explicit, wins (stable across index changes)
  2. SLOP_GPU_INDICES="0,1"         explicit by nvidia-smi index
  3. auto-detect: every card with memory.total >= MIN_VRAM_MIB (the default 16 GB)

UUIDs are preferred over indices: nvidia-smi indices change when cards come or go
(the Quadro K1200 dropping off the 620 driver moved the A4000s from 1-2 to 0-1), while
UUIDs are stable — and slop/gpu/ already keys workers by UUID.

Used by slop/gen/comfyui.py (hand-off / teardown / busy checks). The Ollama router's
CUDA_VISIBLE_DEVICES stays machine config (systemd override); the router check is
index-agnostic.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field

DEFAULT_MIN_VRAM_MIB = 16000   # auto-detect: cards at least this big are render GPUs
DEFAULT_FREE_MIB = 2000        # a render GPU counts as free below this


@dataclass
class GpuConfig:
    uuids: list[str]                       # nvidia-smi UUIDs of the render GPUs
    free_mib: int = DEFAULT_FREE_MIB
    min_vram_mib: int = DEFAULT_MIN_VRAM_MIB
    source: str = "auto"                   # "env-uuids" | "env-indices" | "auto"


def _all_gpus() -> list[dict]:
    """One nvidia-smi snapshot: index, uuid, name, memory.total/used (MiB)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5 or not parts[1].startswith("GPU-"):
            continue
        try:
            total, used = int(parts[3]), int(parts[4])
        except ValueError:
            continue
        gpus.append({"index": int(parts[0]), "uuid": parts[1], "name": parts[2],
                     "total_mib": total, "used_mib": used})
    return gpus


def load() -> GpuConfig:
    """The render-GPU config. Explicit env beats auto-detect; auto-detect is the
    historical behavior (every card with >= 16 GB)."""
    uuids_env = os.environ.get("SLOP_GPU_UUIDS", "").strip()
    if uuids_env:
        uuids = [u.strip() for u in uuids_env.split(",") if u.strip()]
        return GpuConfig(uuids=uuids, source="env-uuids")
    idx_env = os.environ.get("SLOP_GPU_INDICES", "").strip()
    if idx_env:
        gpus = _all_gpus()
        want = {int(x) for x in idx_env.split(",") if x.strip().isdigit()}
        uuids = [g["uuid"] for g in gpus if g["index"] in want]
        if not uuids:
            raise RuntimeError(f"SLOP_GPU_INDICES={idx_env} matches no GPU (found indices "
                               f"{[g['index'] for g in gpus]})")
        return GpuConfig(uuids=uuids, source="env-indices")
    gpus = _all_gpus()
    uuids = [g["uuid"] for g in gpus if g["total_mib"] >= DEFAULT_MIN_VRAM_MIB]
    return GpuConfig(uuids=uuids, source="auto")


def render_gpus(cfg: GpuConfig | None = None) -> list[dict]:
    """The render GPUs with live memory.used (MiB), from one nvidia-smi snapshot."""
    cfg = cfg or load()
    by_uuid = {g["uuid"]: g for g in _all_gpus()}
    return [by_uuid[u] for u in cfg.uuids if u in by_uuid]


def total_vram_mib(cfg: GpuConfig | None = None) -> int:
    """Total VRAM (MiB) across the render GPUs, from one nvidia-smi snapshot. This is
    what the capacity gate (comfyui.check_capacity) checks a job's measured requirement
    against: ComfyUI/PyTorch span every visible card, so the constraint is TOTAL VRAM,
    not card count, card size, or vendor — 2x16, 2x24, 24+16, 24+8, or a single 32 GB
    card all work as long as the sum is enough."""
    cfg = cfg or load()
    return sum(g["total_mib"] for g in render_gpus(cfg))
