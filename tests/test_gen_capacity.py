"""Local-render capacity gate (slop/gen/comfyui.py check_capacity): a job is refused,
before the hand-off, when the render GPUs' total VRAM is below the job's measured
requirement. The gate is on TOTAL VRAM (ComfyUI/PyTorch span every visible card), so
2x16, 2x24, 24+16, 24+8, and a single 32 GB card all pass H3/FLUX; a single 24 GB
card does not. Offline (nvidia-smi is monkeypatched)."""
from __future__ import annotations

import pytest

from slop.gen import comfyui


def _set_gpus(monkeypatch, *cards):
    """cards: (name, total_mib) tuples -> one nvidia-smi snapshot, all of them forced in
    via SLOP_GPU_INDICES (so the test exercises the capacity math, not the auto-detect
    16 GB threshold — that is covered in test_gpu_config.py)."""
    monkeypatch.setenv("SLOP_GPU_UUIDS", "")
    monkeypatch.setenv("SLOP_GPU_INDICES", ",".join(str(i) for i in range(len(cards))))
    gpus = [{"index": i, "uuid": f"GPU-{i}", "name": n, "total_mib": t, "used_mib": 0}
            for i, (n, t) in enumerate(cards)]
    monkeypatch.setattr(comfyui.gpc, "_all_gpus", lambda: gpus)


def test_h3_passes_two_16gb(monkeypatch):
    _set_gpus(monkeypatch, ("A4000", 16376), ("A4000", 16376))
    comfyui.check_capacity("h3")      # 32.7 GiB total >= 28.7


def test_h3_passes_two_24gb(monkeypatch):
    _set_gpus(monkeypatch, ("RTX4090", 24564), ("RTX4090", 24564))
    comfyui.check_capacity("h3")


def test_h3_passes_mismatched_24_16(monkeypatch):
    _set_gpus(monkeypatch, ("RTX4090", 24564), ("A4000", 16376))
    comfyui.check_capacity("h3")      # 40.9 GiB total


def test_h3_passes_mismatched_24_8(monkeypatch):
    _set_gpus(monkeypatch, ("RTX4090", 24564), ("RTX3060", 12288))
    comfyui.check_capacity("h3")      # 36.8 GiB total


def test_h3_passes_single_32gb(monkeypatch):
    _set_gpus(monkeypatch, ("A6000", 32768))
    comfyui.check_capacity("h3")      # 32 GiB >= 28.7


def test_h3_fails_single_24gb(monkeypatch):
    _set_gpus(monkeypatch, ("RTX4090", 24564))
    with pytest.raises(comfyui.ProviderError):
        comfyui.check_capacity("h3")      # 24 GiB < 28.7


def test_h3_fails_single_16gb(monkeypatch):
    _set_gpus(monkeypatch, ("A4000", 16376))
    with pytest.raises(comfyui.ProviderError):
        comfyui.check_capacity("h3")


def test_flux_fails_single_24gb(monkeypatch):
    _set_gpus(monkeypatch, ("RTX4090", 24564))
    with pytest.raises(comfyui.ProviderError):
        comfyui.check_capacity("flux")


def test_qwen_passes_single_16gb(monkeypatch):
    _set_gpus(monkeypatch, ("A4000", 16376))
    comfyui.check_capacity("qwen")      # 15.5 GiB < 16


def test_yue2_passes_single_16gb(monkeypatch):
    _set_gpus(monkeypatch, ("A4000", 16376))
    comfyui.check_capacity("yue2")      # 4.5 GiB


def test_gpu_env_restricted_to_render_gpus(monkeypatch):
    # 3 cards, render GPUs = the two big ones -> CUDA_VISIBLE_DEVICES="0,1"
    gpus = [
        {"index": 0, "uuid": "GPU-0", "name": "A4000", "total_mib": 16376, "used_mib": 0},
        {"index": 1, "uuid": "GPU-1", "name": "A4000", "total_mib": 16376, "used_mib": 0},
        {"index": 2, "uuid": "GPU-2", "name": "K1200", "total_mib": 4096, "used_mib": 0},
    ]
    monkeypatch.setenv("SLOP_GPU_UUIDS", "GPU-0,GPU-1")
    monkeypatch.setattr(comfyui.gpc, "_all_gpus", lambda: gpus)
    assert comfyui.gpu_env() == {"CUDA_VISIBLE_DEVICES": "0,1"}


def test_gpu_env_noop_when_all_cards(monkeypatch):
    gpus = [
        {"index": 0, "uuid": "GPU-0", "name": "A4000", "total_mib": 16376, "used_mib": 0},
        {"index": 1, "uuid": "GPU-1", "name": "A4000", "total_mib": 16376, "used_mib": 0},
    ]
    monkeypatch.setenv("SLOP_GPU_UUIDS", "GPU-0,GPU-1")
    monkeypatch.setattr(comfyui.gpc, "_all_gpus", lambda: gpus)
    assert comfyui.gpu_env() == {}
