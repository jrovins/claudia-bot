#!/usr/bin/env bash
# Phase 0: iommu=pt (GRUB) + NVIDIA driver 615 (apt), then reboot.
# Idempotent. Run: sudo bash tools/phase0_prep.sh
set -euo pipefail

[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }

echo "=== 1. iommu=pt in GRUB ==="
GRUB=/etc/default/grub
if grep -qE 'iommu=pt' "$GRUB"; then
  echo "iommu=pt already present"
else
  sed -i 's/^GRUB_CMDLINE_LINUX="\(.*\)"/GRUB_CMDLINE_LINUX="\1 iommu=pt"/' "$GRUB"
  grep -E 'GRUB_CMDLINE_LINUX=' "$GRUB"
fi
grub-mkconfig -o /boot/grub/grub.cfg | tail -1

echo
echo "=== 2. NVIDIA driver 615 (apt; replaces the 580 metapackage, DKMS builds vs current kernel) ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y nvidia-driver-615
nvidia-smi --query-gpu=index,driver_version --format=csv,noheader || true

echo
echo "=== 3. Post-reboot checks (run after the reboot) ==="
cat <<'EOF'
  nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader   # expect 615.x
  cat /proc/cmdline | grep -o 'iommu=pt'
  dmesg | grep -iE 'amd-vi|iommu' | head -5        # empty => enable IOMMU/AMD-Vi in UEFI, reboot
  systemctl status ollama
  ~/ComfyUI/venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
EOF

echo
echo "=== 4. Rebooting in 10 s (Ctrl-C to cancel) ==="
sleep 10
reboot
