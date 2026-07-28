# Training Fast Code Pruner

Run commands from the repository root.

## Inputs

Download the released training corpus and Qwen2.5-Coder base model into:

```text
.artifacts/data/swe-pruner-training-dataset-py.jsonl
.artifacts/models/Qwen2.5-Coder-0.5B
```

The expected dataset metadata is recorded in
`train/reproduction_artifacts.json`. The launcher uses the same deterministic
90/10 split with seed 43, producing 55,065 training and 6,119 validation
examples.

## Lightweight hard-label run

```bash
bash train/train_fast_code_pruner.sh
```

The launcher configures:

- Qwen2.5-Coder-0.5B, stopped after decoder layer 17
- attention removed from layers 6, 16, and 17
- rank-8 LoRA on the retained attention and MLP projections
- 896→2432 gated PolyNorm expansion
- one 16-head bidirectional full-attention fusion layer
- CRF prune/keep head
- dynamic padding and token-budgeted microbatches
- seed 43 and effective batch size 128

It trains directly from the JSONL line labels. It does not generate or load
teacher targets and does not enable knowledge distillation.

Every setting can be overridden through environment variables:

```bash
EPOCHS=1 \
LR=0.0001 \
BACKBONE_LR=0.00002 \
LOG_DIR=llm_experiments/my-fast-code-pruner-run \
bash train/train_fast_code_pruner.sh
```

W&B is opt-in:

```bash
WANDB_PROJECT=swe-pruner \
WANDB_RUN_NAME=fast-code-pruner-hard-label-seed43 \
bash train/train_fast_code_pruner.sh
```

The retained 82.48% checkpoint came from a broader internal model search. This
small public recipe matches its architecture and core optimization settings,
but is not claimed as a bit-for-bit reproduction of that selected checkpoint.

## Outputs

```text
llm_experiments/fast-code-pruner-hard-label-seed43/
├── best_model.pt
├── model_config.json
├── metrics.json
├── training_state.pt
├── eval_with_token_scores.jsonl
└── events.out.tfevents.*
```

## Resume

```bash
bash train/train_fast_code_pruner.sh \
  --resume-from \
  llm_experiments/fast-code-pruner-hard-label-seed43/training_state.pt
```

## Export for native vLLM

```bash
.venv-vllm/bin/python -m train.scripts.export_vllm_checkpoint \
  llm_experiments/fast-code-pruner-hard-label-seed43 \
  llm_experiments/fast-code-pruner-hard-label-seed43/vllm-model \
  --base-model .artifacts/models/Qwen2.5-Coder-0.5B
```

Start the local server:

```bash
bash train/serve_vllm_pruner.sh
```

No Hugging Face or GitHub upload is performed by any of these commands.
