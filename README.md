# Fast Code Pruner

Fast, task-aware context pruning for coding agents, derived from
[SWE-Pruner](https://github.com/Ayanami1314/swe-pruner). The released model
uses a compact Qwen2.5-Coder backbone, native vLLM serving, and a
bidirectional CRF pruning head.

[GitHub repository](https://github.com/rotem154154/fast-code-pruner) ·
[Hugging Face model](https://huggingface.co/irotem98/fast-code-pruner) ·
[Original SWE-Pruner project](https://github.com/Ayanami1314/swe-pruner)

## Architecture

```text
Original Code-Pruner                         Fast Code Pruner

Qwen3 layers 1–28                           Qwen2.5-Coder layers 1–17
frozen backbone                             frozen weights + rank-8 LoRA
          │                                           │
hidden layers 7 + 14 + 28                   normalized hidden layer 17
3 × 1024 → concatenate 3072                 896 → gated PolyNorm → 2432
          │                                           │
1× bidirectional full attention             1× bidirectional full attention
8 heads, width 3072                         16 heads, width 2432
          │                                           │
CRF emissions: 3072 → 256 → 2               CRF emissions: 2432 → 128 → 2
```

Fast Code Pruner uses only the normalized final-layer representation and
physically skips the three removed attention branches. The exported vLLM model
contains merged dense weights, so it does not require a LoRA adapter at serving
time. Prefix caching is disabled because the bidirectional pruning head
consumes the complete sequence.

## Validation

The retained checkpoint is evaluated on the fixed 6,119-example seed-43
validation split.

| Model | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ |
|---|---:|---:|---:|---:|
| **fast-code-pruner** | **85.94%** | **81.49%** | **83.49%** | **82.48%** |
| code-pruner | 84.07% | 80.02% | 80.91% | 80.46% |

Checkpoint metrics are stored in:

```text
llm_experiments/qwen25-pruned-polynorm-nanbeige-kd-7h-sweep/
  runs/001-kd-search-weight-0.4-ac3262/metrics.json
```

## Serving performance

End-to-end HTTP throughput for the retained Qwen2.5 checkpoint:

| Model | Backend | Concurrency 1 ↑ | Concurrency 16 ↑ |
|---|---|---:|---:|
| **fast-code-pruner** | vLLM 0.13.0 | **79.0 req/s** | **143.4 req/s** |
| fast-code-pruner | Hugging Face | 16.01 req/s | 16.03 req/s |
| code-pruner | Hugging Face | 9.83 req/s | 10.03 req/s |

The vLLM results are medians of three 1,000-request runs over the same 100
validation examples on one NVIDIA RTX PRO 6000 Blackwell Server Edition.
Prefix caching was disabled. The corresponding median model-input throughput
was 56.1k tokens/s at concurrency 1 and 101.8k tokens/s at concurrency 16.
`fast-code-pruner` Hugging Face results are medians of three 100-request runs
with an 8,192-token model length, matching the serialized legacy endpoint. The
original `code-pruner` row uses its Hugging Face backend benchmark.

## Native vLLM serving

Install the native vLLM package directly from the model repository:

```bash
pip install \
  "fast-code-pruner[vllm] @ https://huggingface.co/irotem98/fast-code-pruner/resolve/main/package/fast_code_pruner-0.1.0-py3-none-any.whl"

fast-code-pruner serve
```

For the current local export:

```bash
bash train/serve_vllm_pruner.sh
```

```bash
curl http://localhost:8000/prune \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Where is authentication checked?",
    "code": "def authenticate(user):\n    return user.is_active",
    "threshold": 0.5
  }'
```

## Lightweight hard-label training

Place the dataset and base model at:

```text
.artifacts/data/swe-pruner-training-dataset-py.jsonl
.artifacts/models/Qwen2.5-Coder-0.5B
```

Then run:

```bash
bash train/train_fast_code_pruner.sh
```

Optional W&B logging is enabled only when requested:

```bash
WANDB_PROJECT=swe-pruner \
WANDB_RUN_NAME=fast-code-pruner-hard-label-seed43 \
bash train/train_fast_code_pruner.sh
```

This public recipe uses the retained model's architecture, seed, data split,
batching, and optimizer scale. It trains directly from line labels and contains
no teacher-target generation or knowledge-distillation stage. Because the
retained 82.48% checkpoint was selected from a broader internal search, this
lightweight recipe should not be presented as a bit-for-bit reproduction of
that score.

## Export

```bash
.venv-vllm/bin/python -m train.scripts.export_vllm_checkpoint \
  llm_experiments/fast-code-pruner-hard-label-seed43 \
  llm_experiments/fast-code-pruner-hard-label-seed43/vllm-model \
  --base-model .artifacts/models/Qwen2.5-Coder-0.5B
```

## Requirements

- Linux and an NVIDIA CUDA GPU
- Python 3.12
- vLLM 0.13.0 for native serving

## Attribution

Fast Code Pruner builds on
[SWE-Pruner](https://github.com/Ayanami1314/swe-pruner) and
[Qwen2.5-Coder-0.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B).
Please cite the original SWE-Pruner work when using this model.
