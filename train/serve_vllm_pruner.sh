#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_BIN="${VLLM_BIN:-${REPO_ROOT}/.venv-vllm/bin/vllm}"
MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/llm_experiments/swe-pruner-best-stop18-3epoch/vllm-model}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-swe-pruner}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.20}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"

if [[ ! -x "${VLLM_BIN}" ]]; then
  echo "vLLM executable not found: ${VLLM_BIN}" >&2
  exit 1
fi
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Exported vLLM model not found: ${MODEL_PATH}" >&2
  exit 1
fi

export VLLM_PLUGINS="${VLLM_PLUGINS:-swe_pruner}"
export SWE_PRUNER_SERVED_MODEL_NAME="${SERVED_MODEL_NAME}"

eager_args=()
if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  eager_args+=(--enforce-eager)
fi

exec "${VLLM_BIN}" serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --runner pooling \
  --convert none \
  --dtype float16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --no-enable-prefix-caching \
  --middleware swe_pruner.vllm_middleware.SwePrunerPruneMiddleware \
  --host "${HOST}" \
  --port "${PORT}" \
  "${eager_args[@]}"
