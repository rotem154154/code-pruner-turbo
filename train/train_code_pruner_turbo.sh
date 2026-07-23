#!/usr/bin/env bash
set -euo pipefail

# Focused two-epoch recipe for the released Code Pruner Turbo architecture.
# Every setting can still be overridden through the environment.
export LOG_DIR="${LOG_DIR:-llm_experiments/code-pruner-turbo-2epoch}"
export EPOCHS="${EPOCHS:-2}"
# The published checkpoint was selected after epoch 2 of a run whose cosine
# schedule was planned for 3 epochs. Preserve that winning LR trajectory while
# avoiding the unnecessary third epoch.
export SCHEDULER_EPOCHS="${SCHEDULER_EPOCHS:-3}"
export LR="${LR:-0.000375}"
export MAX_GRAD_NORM="${MAX_GRAD_NORM:-0}"
export WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
export DROPOUT="${DROPOUT:-0.1}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
export HIDDEN_SIZE="${HIDDEN_SIZE:-128}"
export NUM_FINETUNE_LAYERS="${NUM_FINETUNE_LAYERS:-0}"
export NUM_FUSION_LAYERS="${NUM_FUSION_LAYERS:-1}"
export NUM_HEADS="${NUM_HEADS:-16}"
export USE_MULTI_LAYER_FUSION="${USE_MULTI_LAYER_FUSION:-0}"
export LAST_LAYER_EXPANSION_SIZE="${LAST_LAYER_EXPANSION_SIZE:-2432}"
export LAST_LAYER_ADAPTER_TYPE="${LAST_LAYER_ADAPTER_TYPE:-gated}"
export LAST_LAYER_ACTIVATION="${LAST_LAYER_ACTIVATION:-silu}"
export BACKBONE_STOP_LAYER="${BACKBONE_STOP_LAYER:-18}"
export ATTENTION_TYPE="${ATTENTION_TYPE:-full}"
export MICRO_BATCH="${MICRO_BATCH:-32}"
export GLOBAL_BATCH="${GLOBAL_BATCH:-128}"
export MAX_LENGTH="${MAX_LENGTH:-8192}"
export MAX_TOKENS_PER_MICROBATCH="${MAX_TOKENS_PER_MICROBATCH:-240000}"
export MAX_ATTENTION_ELEMENTS_PER_MICROBATCH="${MAX_ATTENTION_ELEMENTS_PER_MICROBATCH:-64000000}"
export LENGTH_BUCKET_MULTIPLIER="${LENGTH_BUCKET_MULTIPLIER:-8}"
export CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-50}"

exec bash train/reproduce_single_gpu.sh "$@"
