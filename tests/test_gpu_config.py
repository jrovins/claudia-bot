"""Render-GPU config (slop/gpu/config.py): single source of truth for which GPUs local
renders use. Explicit env (SLOP_GPU_UUIDS / SLOP_GPU_INDICES) beats auto-detect (cards
>= 16 GB); UUID-keyed so it is stable across index changes. Offline (no nvidia-smi
needed for the env paths)."""
from __future__ import annotations

import pytest

from slop.gpu import config as gpc


def test_env_uuids_wins(monkeypatch):
    monkeypatch.setenv("SLOP_GPU_UUIDS", "GPU-a,GPU-b")
    monkeypatch.delenv("SLOP_GPU_INDICES", raising=False)
    c = gpc.load()
    assert c.uuids == ["GPU-a", "GPU-b"]
    assert c.source == "env-uuids"


def test_env_uuids_trims_and_drops_empty(monkeypatch):
    monkeypatch.setenv("SLOP_GPU_UUIDS", " GPU-a , ,GPU-b ")
    c = gpc.load()
    assert c.uuids == ["GPU-a", "GPU-b"]


def test_env_indices_resolves_to_uuids(monkeypatch):
    monkeypatch.delenv("SLOP_GPU_UUIDS", raising=False)
    monkeypatch.setenv("SLOP_GPU_INDICES", "0,1")
    monkeypatch.setattr(gpc, "_all_gpus", lambda: [
        {"index": 0, "uuid": "GPU-0", "name": "A4000", "total_mib": 16376, "used_mib": 0},
        {"index": 1, "uuid": "GPU-1", "name": "A4000", "total_mib": 16376, "used_mib": 0},
        {"index": 2, "uuid": "GPU-2", "name": "K1200", "total_mib": 4096, "used_mib": 0},
    ])
    c = gpc.load()
    assert c.uuids == ["GPU-0", "GPU-1"]
    assert c.source == "env-indices"


def test_env_indices_no_match_raises(monkeypatch):
    monkeypatch.delenv("SLOP_GPU_UUIDS", raising=False)
    monkeypatch.setenv("SLOP_GPU_INDICES", "9")
    monkeypatch.setattr(gpc, "_all_gpus", lambda: [
        {"index": 0, "uuid": "GPU-0", "name": "A4000", "total_mib": 16376, "used_mib": 0},
    ])
    with pytest.raises(RuntimeError):
        gpc.load()


def test_auto_detect_picks_big_cards(monkeypatch):
    monkeypatch.delenv("SLOP_GPU_UUIDS", raising=False)
    monkeypatch.delenv("SLOP_GPU_INDICES", raising=False)
    monkeypatch.setattr(gpc, "_all_gpus", lambda: [
        {"index": 0, "uuid": "GPU-0", "name": "A4000", "total_mib": 16376, "used_mib": 0},
        {"index": 1, "uuid": "GPU-1", "name": "A4000", "total_mib": 16376, "used_mib": 0},
        {"index": 2, "uuid": "GPU-2", "name": "K1200", "total_mib": 4096, "used_mib": 0},
    ])
    c = gpc.load()
    assert c.uuids == ["GPU-0", "GPU-1"]
    assert c.source == "auto"
    assert c.free_mib == gpc.DEFAULT_FREE_MIB


def test_render_gpus_filters_to_config(monkeypatch):
    allg = [
        {"index": 0, "uuid": "GPU-0", "name": "A4000", "total_mib": 16376, "used_mib": 100},
        {"index": 1, "uuid": "GPU-1", "name": "A4000", "total_mib": 16376, "used_mib": 200},
        {"index": 2, "uuid": "GPU-2", "name": "K1200", "total_mib": 4096, "used_mib": 300},
    ]
    monkeypatch.setattr(gpc, "_all_gpus", lambda: allg)
    c = gpc.GpuConfig(uuids=["GPU-0", "GPU-1"], source="env-uuids")
    out = gpc.render_gpus(c)
    assert [g["uuid"] for g in out] == ["GPU-0", "GPU-1"]
    assert all(g["used_mib"] >= 0 for g in out)


def test_total_vram_sums_render_gpus(monkeypatch):
    monkeypatch.setattr(gpc, "_all_gpus", lambda: [
        {"index": 0, "uuid": "GPU-0", "name": "A4000", "total_mib": 16376, "used_mib": 0},
        {"index": 1, "uuid": "GPU-1", "name": "A4000", "total_mib": 16376, "used_mib": 0},
        {"index": 2, "uuid": "GPU-2", "name": "K1200", "total_mib": 4096, "used_mib": 0},
    ])
    c = gpc.GpuConfig(uuids=["GPU-0", "GPU-1"], source="env-uuids")
    assert gpc.total_vram_mib(c) == 16376 * 2


def test_total_vram_mismatched_combo(monkeypatch):
    # 24 GB + 8 GB: the sum is what matters, not the individual sizes
    monkeypatch.setattr(gpc, "_all_gpus", lambda: [
        {"index": 0, "uuid": "GPU-0", "name": "RTX4090", "total_mib": 24564, "used_mib": 0},
        {"index": 1, "uuid": "GPU-1", "name": "RTX3060", "total_mib": 12288, "used_mib": 0},
    ])
    c = gpc.GpuConfig(uuids=["GPU-0", "GPU-1"], source="env-uuids")
    assert gpc.total_vram_mib(c) == 24564 + 12288
