#!/usr/bin/env bash
# Update Ollama to v0.40.22 (required for qwen4). Run: sudo bash update-ollama.sh
set -euo pipefail
cd /tmp/ollama-update
# verify checksum
grep 'ollama-linux-amd64.tar.zst' sha256sum.txt | sha256sum -c -
systemctl stop ollama
# extract and replace the binary
tar --zstd -xf ollama-linux-amd64.tar.zst
install -m 755 ollama /usr/local/bin/ollama
ollama --version
systemctl start ollama
sleep 3
systemctl is-active ollama
OLLAMA_MODELS=/srv/models/ollama ollama list
