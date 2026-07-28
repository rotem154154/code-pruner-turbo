#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
TORCHRUN="${TORCHRUN:-$REPO_ROOT/.venv/bin/torchrun}"
DATASET="${DATASET:-$REPO_ROOT/.artifacts/data/swe-pruner-training-dataset-py.jsonl}"
MODEL="${MODEL:-$REPO_ROOT/.artifacts/models/Qwen2.5-Coder-0.5B}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/llm_experiments/fast-code-pruner-hard-label-seed43}"
MICRO_BATCH="${MICRO_BATCH:-32}"
GLOBAL_BATCH="${GLOBAL_BATCH:-128}"
EPOCHS="${EPOCHS:-1}"
SCHEDULER_EPOCHS="${SCHEDULER_EPOCHS:-}"
LR="${LR:-1e-4}"
BACKBONE_LR="${BACKBONE_LR:-}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
DROPOUT="${DROPOUT:-0.4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
HIDDEN_SIZE="${HIDDEN_SIZE:-256}"
SEED="${SEED:-42}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
MAX_TOKENS_PER_MICROBATCH="${MAX_TOKENS_PER_MICROBATCH:-240000}"
MAX_ATTENTION_ELEMENTS_PER_MICROBATCH="${MAX_ATTENTION_ELEMENTS_PER_MICROBATCH:-64000000}"
LENGTH_BUCKET_MULTIPLIER="${LENGTH_BUCKET_MULTIPLIER:-8}"
CHECKPOINT_STEPS="${CHECKPOINT_STEPS:-50}"
NUM_HEADS="${NUM_HEADS:-8}"
USE_MULTI_LAYER_FUSION="${USE_MULTI_LAYER_FUSION:-1}"
LAST_LAYER_EXPANSION_SIZE="${LAST_LAYER_EXPANSION_SIZE:-0}"
LAST_LAYER_ADAPTER_TYPE="${LAST_LAYER_ADAPTER_TYPE:-swiglu}"
LAST_LAYER_ACTIVATION="${LAST_LAYER_ACTIVATION:-silu}"
LAST_LAYER_ADAPTER_HIDDEN_SIZE="${LAST_LAYER_ADAPTER_HIDDEN_SIZE:-0}"
LAST_LAYER_ADAPTER_ALPHA="${LAST_LAYER_ADAPTER_ALPHA:-0.1}"
BACKBONE_STOP_LAYER="${BACKBONE_STOP_LAYER:-0}"
PRUNED_ATTENTION_LAYERS="${PRUNED_ATTENTION_LAYERS:-}"
ATTENTION_TYPE="${ATTENTION_TYPE:-full}"
LORA_RANK="${LORA_RANK:-0}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LATENT_MOE_POSITION="${LATENT_MOE_POSITION:-none}"
LATENT_MOE_VARIANT="${LATENT_MOE_VARIANT:-eff}"
LATENT_MOE_ALPHA="${LATENT_MOE_ALPHA:-4}"
LATENT_MOE_BASE_EXPERTS="${LATENT_MOE_BASE_EXPERTS:-4}"
LATENT_MOE_TOP_K="${LATENT_MOE_TOP_K:-2}"
LATENT_MOE_INTERMEDIATE_SIZE="${LATENT_MOE_INTERMEDIATE_SIZE:-256}"
LATENT_MOE_SHARED_EXPERTS="${LATENT_MOE_SHARED_EXPERTS:-0}"
LATENT_MOE_RESIDUAL_SCALE="${LATENT_MOE_RESIDUAL_SCALE:-0.1}"
LATENT_MOE_AUX_LOSS_COEF="${LATENT_MOE_AUX_LOSS_COEF:-0.01}"
LATENT_MOE_Z_LOSS_COEF="${LATENT_MOE_Z_LOSS_COEF:-0.001}"
METRICS_ONLY="${METRICS_ONLY:-0}"

if [[ "$USE_MULTI_LAYER_FUSION" != "0" && "$USE_MULTI_LAYER_FUSION" != "1" ]]; then
  echo "USE_MULTI_LAYER_FUSION must be 0 or 1" >&2
  exit 2
fi

if (( GLOBAL_BATCH % MICRO_BATCH != 0 )); then
  echo "GLOBAL_BATCH must be divisible by MICRO_BATCH" >&2
  exit 2
fi
GRADIENT_ACCUMULATION_STEPS=$((GLOBAL_BATCH / MICRO_BATCH))

WANDB_ARGS=()
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  WANDB_ARGS+=(--wandb-project "$WANDB_PROJECT")
  WANDB_ARGS+=(--wandb-mode "${WANDB_MODE:-online}")
  [[ -n "${WANDB_ENTITY:-}" ]] && WANDB_ARGS+=(--wandb-entity "$WANDB_ENTITY")
  [[ -n "${WANDB_RUN_NAME:-}" ]] && WANDB_ARGS+=(--wandb-run-name "$WANDB_RUN_NAME")
fi

FUSION_ARGS=()
if [[ "$USE_MULTI_LAYER_FUSION" == "1" ]]; then
  FUSION_ARGS+=(--use-multi-layer-fusion)
fi

BACKBONE_LR_ARGS=()
if [[ -n "$BACKBONE_LR" ]]; then
  BACKBONE_LR_ARGS+=(--backbone-lr "$BACKBONE_LR")
fi

SCHEDULER_EPOCH_ARGS=()
if [[ -n "$SCHEDULER_EPOCHS" ]]; then
  SCHEDULER_EPOCH_ARGS+=(--scheduler-epochs "$SCHEDULER_EPOCHS")
fi

PRUNED_ATTENTION_ARGS=()
if [[ -n "$PRUNED_ATTENTION_LAYERS" ]]; then
  PRUNED_ATTENTION_ARGS+=(
    --pruned-attention-layers "$PRUNED_ATTENTION_LAYERS"
  )
fi

METRICS_ARGS=()
if [[ "$METRICS_ONLY" == "1" ]]; then
  METRICS_ARGS+=(--metrics-only)
elif [[ "$METRICS_ONLY" != "0" ]]; then
  echo "METRICS_ONLY must be 0 or 1" >&2
  exit 2
fi

mkdir -p "$LOG_DIR"
"$PYTHON" - "$LOG_DIR/run_metadata.json" <<'PY'
import json
import platform
import subprocess
import sys

import torch
import transformers

output = sys.argv[1]

def command(*args):
    return subprocess.check_output(args, text=True).strip()

metadata = {
    "git_commit": command("git", "rev-parse", "HEAD"),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda_runtime": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
with open(output, "w", encoding="utf-8") as handle:
    json.dump(metadata, handle, indent=2)
PY

# The released checkpoint's backbone matches the base model. The upstream
# Qwen layer lookup made its documented value of 2 an effective no-op.
exec "$TORCHRUN" \
  --nproc_per_node=1 \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=localhost \
  --master_port="${MASTER_PORT:-29500}" \
  train/train_llm/train.py \
  -i "$DATASET" \
  --model-name "$MODEL" \
  --epochs "$EPOCHS" \
  "${SCHEDULER_EPOCH_ARGS[@]}" \
  --lr "$LR" \
  "${BACKBONE_LR_ARGS[@]}" \
  --max-grad-norm "$MAX_GRAD_NORM" \
  --warmup-ratio "$WARMUP_RATIO" \
  --dropout "$DROPOUT" \
  --weight-decay "$WEIGHT_DECAY" \
  --hidden-size "$HIDDEN_SIZE" \
  --seed "$SEED" \
  --log-dir "$LOG_DIR" \
  --num-finetune-layers "${NUM_FINETUNE_LAYERS:-0}" \
  --num-fusion-layers "${NUM_FUSION_LAYERS:-1}" \
  --num-heads "$NUM_HEADS" \
  --last-layer-expansion-size "$LAST_LAYER_EXPANSION_SIZE" \
  --last-layer-adapter-type "$LAST_LAYER_ADAPTER_TYPE" \
  --last-layer-activation "$LAST_LAYER_ACTIVATION" \
  --last-layer-adapter-hidden-size "$LAST_LAYER_ADAPTER_HIDDEN_SIZE" \
  --last-layer-adapter-alpha "$LAST_LAYER_ADAPTER_ALPHA" \
  --backbone-stop-layer "$BACKBONE_STOP_LAYER" \
  "${PRUNED_ATTENTION_ARGS[@]}" \
  --attention-type "$ATTENTION_TYPE" \
  --lora-rank "$LORA_RANK" \
  --lora-alpha "$LORA_ALPHA" \
  --lora-dropout "$LORA_DROPOUT" \
  --latent-moe-position "$LATENT_MOE_POSITION" \
  --latent-moe-variant "$LATENT_MOE_VARIANT" \
  --latent-moe-alpha "$LATENT_MOE_ALPHA" \
  --latent-moe-base-experts "$LATENT_MOE_BASE_EXPERTS" \
  --latent-moe-top-k "$LATENT_MOE_TOP_K" \
  --latent-moe-intermediate-size "$LATENT_MOE_INTERMEDIATE_SIZE" \
  --latent-moe-shared-experts "$LATENT_MOE_SHARED_EXPERTS" \
  --latent-moe-residual-scale "$LATENT_MOE_RESIDUAL_SCALE" \
  --latent-moe-aux-loss-coef "$LATENT_MOE_AUX_LOSS_COEF" \
  --latent-moe-z-loss-coef "$LATENT_MOE_Z_LOSS_COEF" \
  --batch-size "$MICRO_BATCH" \
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
  --effective-batch-size "$GLOBAL_BATCH" \
  --dynamic-padding \
  --max-tokens-per-microbatch "$MAX_TOKENS_PER_MICROBATCH" \
  --max-attention-elements-per-microbatch "$MAX_ATTENTION_ELEMENTS_PER_MICROBATCH" \
  --length-bucket-multiplier "$LENGTH_BUCKET_MULTIPLIER" \
  --max-length "$MAX_LENGTH" \
  --checkpoint-steps "$CHECKPOINT_STEPS" \
  --compression-head-type crf \
  --compression-loss-type focal \
  --auto-focal-alpha \
  "${FUSION_ARGS[@]}" \
  --use-sample-level-aggregation \
  "${WANDB_ARGS[@]}" \
  "${METRICS_ARGS[@]}" \
  "$@"
