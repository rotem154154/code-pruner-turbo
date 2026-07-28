#!/usr/bin/env bash
set -euo pipefail

# Lightweight hard-label recipe for the Fast Code Pruner architecture.
# It intentionally has no teacher-target generation or distillation stage.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export DATASET="${DATASET:-${REPO_ROOT}/.artifacts/data/swe-pruner-training-dataset-py.jsonl}"
export MODEL="${MODEL:-${REPO_ROOT}/.artifacts/models/Qwen2.5-Coder-0.5B}"
export LOG_DIR="${LOG_DIR:-${REPO_ROOT}/llm_experiments/fast-code-pruner-hard-label-seed43}"

export EPOCHS="${EPOCHS:-2}"
export SCHEDULER_EPOCHS="${SCHEDULER_EPOCHS:-3}"
export LR="${LR:-0.00015}"
export BACKBONE_LR="${BACKBONE_LR:-0.00003}"
export MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
export WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
export DROPOUT="${DROPOUT:-0.1}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"

export MICRO_BATCH="${MICRO_BATCH:-16}"
export GLOBAL_BATCH="${GLOBAL_BATCH:-128}"
export MAX_LENGTH="${MAX_LENGTH:-8192}"
export MAX_TOKENS_PER_MICROBATCH="${MAX_TOKENS_PER_MICROBATCH:-40000}"
export MAX_ATTENTION_ELEMENTS_PER_MICROBATCH="${MAX_ATTENTION_ELEMENTS_PER_MICROBATCH:-48000000}"
export LENGTH_BUCKET_MULTIPLIER="${LENGTH_BUCKET_MULTIPLIER:-8}"
export CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-50}"

export HIDDEN_SIZE="${HIDDEN_SIZE:-128}"
export NUM_FINETUNE_LAYERS="${NUM_FINETUNE_LAYERS:-0}"
export NUM_FUSION_LAYERS="${NUM_FUSION_LAYERS:-1}"
export NUM_HEADS="${NUM_HEADS:-16}"
export USE_MULTI_LAYER_FUSION="${USE_MULTI_LAYER_FUSION:-0}"
export LAST_LAYER_EXPANSION_SIZE="${LAST_LAYER_EXPANSION_SIZE:-2432}"
export LAST_LAYER_ADAPTER_TYPE="${LAST_LAYER_ADAPTER_TYPE:-gated}"
export LAST_LAYER_ACTIVATION="${LAST_LAYER_ACTIVATION:-polynorm}"
export BACKBONE_STOP_LAYER="${BACKBONE_STOP_LAYER:-17}"
export PRUNED_ATTENTION_LAYERS="${PRUNED_ATTENTION_LAYERS:-6,16,17}"
export ATTENTION_TYPE="${ATTENTION_TYPE:-full}"
export LORA_RANK="${LORA_RANK:-8}"
export LORA_ALPHA="${LORA_ALPHA:-16}"
export LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
export SEED="${SEED:-43}"

test -f "${DATASET}"
test -f "${MODEL}/config.json"

exec "${SCRIPT_DIR}/reproduce_single_gpu.sh" \
  --input-format plain_pruner \
  --focal-gamma 1.5 \
  --lambda-score 0 \
  --kd-mode none \
  --kd-weight 0 \
  "$@"
