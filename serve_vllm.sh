#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-unsloth/Qwen3-VL-4B-Thinking-unsloth-bnb-4bit}"
ADAPTER_MODEL="${ADAPTER_MODEL:-DrStrangel0ve/Qwen3-VL-4B-SpreadsheetBench-QLoRA}"
SERVED_LORA_NAME="${SERVED_LORA_NAME:-spreadsheet}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

exec vllm serve "$BASE_MODEL" \
  --enable-lora \
  --lora-modules "${SERVED_LORA_NAME}=${ADAPTER_MODEL}" \
  --max-model-len "$MAX_MODEL_LEN"
