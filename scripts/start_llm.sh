#!/usr/bin/env bash
# Serve the translation LLM locally with vLLM (OpenAI-compatible API on :8000).
# Use a separate env: pip install vllm
# On a 24 GB GPU shared with ASR/TTS/MuseTalk, cap memory with --gpu-memory-utilization.
set -euo pipefail
MODEL="${1:-Qwen/Qwen3-8B}"
vllm serve "$MODEL" \
  --port 8000 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.35 \
  --enable-prefix-caching
