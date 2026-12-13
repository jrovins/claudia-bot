#!/usr/bin/env bash
# B.1 end-to-end test: run the local provider module directly with a synthetic
# clip. The provider itself manages the full GPU hand-off (stops loaded Ollama
# models, waits for the A4000s to free, starts a fresh ComfyUI, tears it down
# after the render). Run from a terminal, NOT from the orchestrator session.
#   bash claudia-bot/tools/run_b1_test.sh
set -uo pipefail
export OLLAMA_MODELS=/srv/models/ollama
MODEL="${SLOP_OLLAMA_HANDOFF_MODEL:-}"

echo ">> running the B.1 test (provider manages ComfyUI + GPU hand-off)"
cd "$(dirname "$0")/.."
~/.claudia/venv/bin/python tools/test_comfyui_local.py
rc=$?

echo ">> restoring the orchestrator model"
OLLAMA_MODELS=/srv/models/ollama ollama start "${MODEL:-qwen3.8-mtp-draft3}" 2>/dev/null || true
echo ">> test exit code: $rc"
exit $rc
