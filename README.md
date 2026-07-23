# Code Pruner Turbo

Fast, task-aware code pruning derived from
[SWE-Pruner](https://github.com/Ayanami1314/swe-pruner), with a shorter
layer-18 backbone, a redesigned pruning head, and native vLLM serving.

[Hugging Face model](https://huggingface.co/irotem98/code-pruner-turbo) ·
[Original project](https://github.com/Ayanami1314/swe-pruner)

## Quickstart

```bash
pip install \
  "code-pruner-turbo[vllm] @ https://huggingface.co/irotem98/code-pruner-turbo/resolve/main/package/code_pruner_turbo-0.2.0-py3-none-any.whl"

code-pruner-turbo serve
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

## What changed

### Faster training

Training uses length-bucketed dynamic padding, token-budgeted microbatches,
Flash Attention 2, and a frozen FP16 backbone while preserving an effective
batch size of 128. The backbone also exits after layer 18 instead of executing
all 28 layers.

On one NVIDIA RTX PRO 6000 Blackwell Server Edition, one epoch fell from
**3h 49m 45s to about 12m 30s: 18.4× faster**. The released dataset averages
702 formatted tokens, so dynamic padding avoids most of the work caused by
padding every example to 8,192 tokens.

### Architecture: before and after

```text
Original SWE-Pruner                         Code Pruner Turbo

Qwen3, layers 1–28 (frozen)                Qwen3, layers 1–18 (frozen)
          │                                          │
 hidden 7 + 14 + 28                         normalized hidden 18
 3 × 1024 → concat 3072                         1024 → gated SiLU → 2432
          │                                          │
 1× bidirectional full attention            1× bidirectional full attention
 8 heads, width 3072                         16 heads, width 2432
          │                                          │
 CRF head: 3072 → 256 → 2                   CRF head: 2432 → 128 → 2
```

The original head concatenated three intermediate representations and required
all 28 decoder blocks plus retained hidden states. Turbo uses only the final
layer-18 representation, which maps cleanly onto vLLM's execution model.
Its learned 1024→2432 gated SiLU projection restores head capacity before
16-head bidirectional attention. The backbone stays frozen; trainable
parameters decrease from **38.6M to 29.0M**.

Prefix caching is disabled because the bidirectional attention head needs the
complete sequence representation.

## Results

### Serving performance

| Model | Backend | Concurrency 1 ↑ | Concurrency 16 ↑ |
|---|---|---:|---:|
| **code-pruner-turbo** | vLLM | **70.3 req/s** | **133.0 req/s** |
| code-pruner-turbo | Hugging Face | 17.4 req/s | 18.1 req/s |
| code-pruner | Hugging Face | 9.83 req/s | 10.03 req/s |

### Validation quality

| Model | Loss ↓ | Compression loss ↓ | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **code-pruner-turbo** | **0.2302** | **0.2418** | **84.75%** | **81.41%** | 80.85% | **81.13%** |
| code-pruner | 0.3088 | 0.3250 | 84.07% | 80.02% | **80.91%** | 80.46% |

Serving was measured end-to-end on one RTX PRO 6000. Both validation rows use
the same 6,119-example split.

## Train the released architecture

Place the released Python dataset and Qwen base model at:

```text
.artifacts/data/swe-pruner-training-dataset-py.jsonl
.artifacts/models/Qwen3-Reranker-0.6B
```

Then run the focused two-epoch recipe:

```bash
WANDB_PROJECT=swe-pruner \
WANDB_RUN_NAME=code-pruner-turbo-2epoch \
bash train/train_code_pruner_turbo.sh
```

The launcher trains only the Turbo head with the final settings: layer 18,
1024→2432 gated SiLU, one 16-head bidirectional full-attention layer, CRF focal
loss, learning rate `3.75e-4`, dropout `0.1`, and 10% of the first epoch as
linear warmup. The released weights were selected after epoch 2 of a run
scheduled for three epochs, so this recipe stops after epoch 2 while retaining
the original three-epoch cosine-schedule horizon. It saves the best
validation-F1 checkpoint, resumable optimizer state, metrics, and configuration
under `llm_experiments/code-pruner-turbo-2epoch/`.

Export the result for native vLLM serving:

```bash
.venv-vllm/bin/python -m train.scripts.export_vllm_checkpoint \
  llm_experiments/code-pruner-turbo-2epoch \
  llm_experiments/code-pruner-turbo-2epoch/vllm-model \
  --base-model .artifacts/models/Qwen3-Reranker-0.6B
```

## Requirements

- Linux, CUDA, and an NVIDIA GPU
- Python 3.12
- vLLM 0.13.0 for native serving

## Attribution

Code Pruner Turbo builds on
[SWE-Pruner](https://github.com/Ayanami1314/swe-pruner) and
[Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).
Please cite the original SWE-Pruner work when using this model.
