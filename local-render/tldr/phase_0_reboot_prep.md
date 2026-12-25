# Phase 0 — `iommu=pt` + NVIDIA Driver 615: Reboot Prep
> Official: `../docs/96-setup-and-hardware.md` § Local GPU stack.


**Date:** 2026-12-13
**Purpose:** mitigate the H3 multi-GPU hard-reset bug (ComfyUI #15760) before sustained
local H3 renders.
**Scope decision (2026-12-13):** the verified mitigation is kernel 7.1.8 + `iommu=pt` +
driver 615.71.09, but this machine's repos (Resolute 26.04) top out at kernel 7.0.0-48.
**Decision: take the driver + `iommu=pt` WITHOUT the kernel upgrade.** The driver and
`iommu=pt` are the two parts that don't need a new kernel; the kernel bump is a bonus
that isn't available.

## What changes

| item | before | after |
|---|---|---|
| GRUB cmdline | (no iommu) | `iommu=pt` added |
| NVIDIA driver | 580.196.07 (apt, DKMS) | **615.78.08** (apt candidate `nvidia-driver-615`; same 615 branch as the verified 615.71.09) |
| kernel | 7.0.0-48 | 7.0.0-48 (unchanged) |

## How to run

One script, as root, reboots at the end:

```bash
cd claudia-bot
sudo bash tools/phase0_prep.sh
```

The script is idempotent (safe to re-run): it adds `iommu=pt` only if missing, regenerates
the GRUB config, installs `nvidia-driver-615` (apt replaces the 580 metapackage; DKMS
builds the module against the current kernel), then reboots.

## Post-reboot verification (run in order)

```bash
# 1. driver
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader   # expect 615.78.08

# 2. iommu=pt on the cmdline
cat /proc/cmdline | grep -o 'iommu=pt'

# 3. IOMMU actually active (AMD-Vi). If this shows nothing, IOMMU is disabled in UEFI —
#    enable it in the BIOS ("IOMMU" / "AMD-Vi" option), reboot, re-check.
dmesg | grep -iE 'amd-vi|iommu' | head -5
ls /sys/kernel/iommu_groups | wc -l    # > 0 when IOMMU is active

# 4. Ollama (systemd) back up and on the A4000s
systemctl status ollama
nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv,noheader

# 5. ComfyUI sees the GPUs
~/ComfyUI/venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

# 6. n8n — now a systemd user service (autostart, enabled 2026-12-13); just check it
systemctl --user status n8n.service    # then http://172.17.0.160:5678
```

## Residual risk (from the issue thread — read before the first post-reboot H3 render)

- The mitigation **reduces but does not eliminate** the hard resets: ~1 in 5 boots enters
  an unstable state where the **first H3 run after boot** can hard-reset the host
  (power-cycle, no kernel panic, no Xid). Once the first post-reboot run completes, the
  host stays stable for hundreds of runs.
- Practical rule: after this reboot, run one **short** H3 render first (the B.1 smoke
  test, `tools/run_b1_test.sh`, from a terminal). If it survives, sustained renders are
  safe until the next reboot.
- The Quadro K1200 (GPU 0) stays out of the picture: Ollama's router carries
  `CUDA_VISIBLE_DEVICES=1,2`, and the ComfyUI providers filter cards by size (≥16 GB).

## What does NOT change

- Kernel (7.0.0-48), the GRUB hugepage/preempt params, Ollama's systemd unit + env,
  ComfyUI install, model locations, n8n, claudia-bot code.
- If a future kernel upgrade to 7.1.x becomes available, it can be added later on its own
  (`apt install linux-image-generic` once 7.1 lands in the repos) — it is not blocking.


## Outcome (2026-12-13, after the user ran the script)

- **Driver is 620.73.04, not 615.** The `nvidia-driver-615` metapackage is a *transitional*
  package that now depends on `nvidia-driver-620`, and 620 pulled the **open kernel
  module** (`nvidia-kernel-source-620-open`). So the machine ended on 620.73.04.
- **The Quadro K1200 dropped off.** The open kernel module only supports Turing (T4) and
  newer; the K1200 is Kepler, so the proprietary driver no longer detects it. `nvidia-smi`
  now shows exactly the two A4000s, re-indexed **0 and 1**. (Branch 580 was the last to
  support Maxwell/Pascal/Volta; the K1200 is Kepler — supported only by the older
  proprietary modules, not the 620 open module.)
- **Consequences:**
  - Ollama's systemd override changed to `CUDA_VISIBLE_DEVICES=0,1` (the A4000s' new
    indices); Ollama is back on both A4000s.
  - `comfyui.py`'s router check was made **index-agnostic** (it requires
    `CUDA_VISIBLE_DEVICES` to be set, not the literal `1,2`); commit `34b2a27`. A note was
    added to make the render-GPU selection configurable for future multi-GPU setups.
  - The user is **dropping the Quadro** and will wire the first A4000 to the physical
    display later (remote desktop in the meantime).
- **`iommu=pt` is on the cmdline but AMD-Vi is still inactive** (0 iommu groups, no AMD-Vi
  lines in dmesg). On AMD the kernel param alone isn't enough — IOMMU/AMD-Vi must also be
  enabled in the UEFI/BIOS. If a first-post-reboot H3 run ever hard-resets the host,
  enable IOMMU/AMD-Vi in the BIOS, reboot, and re-check.
- **Note on the verified mitigation:** the issue thread verified driver **615.71.09**; this
  machine is on **620.73.04** (a later branch). 620 is a superset for the A4000s (Ampere,
  fully supported), so the mitigation intent (modern driver + `iommu=pt`) is met; the
  exact 615.71.09 build is not what installed, because the 615 metapackage forwards to 620.
