"""Export a trained layer-stop checkpoint as a native vLLM pooling model.

Custom LoRA modules are merged into dense Hugging Face-style projection
weights. Physically pruned attention sublayers remain absent from the export;
the vLLM plugin constructs MLP-only decoder blocks for those layers.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer


def _layer_index(name: str) -> int | None:
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "layers":
        return int(parts[1])
    return None


def export_backbone(
    state: dict[str, torch.Tensor],
    training_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], int]:
    """Merge training LoRA modules and return canonical backbone tensors."""

    stop_layer = int(training_config["backbone_stop_layer"])
    pruned_layers = {
        int(layer) - 1
        for layer in training_config.get("pruned_attention_layers", [])
    }
    lora_rank = int(training_config.get("lora_rank", 0))
    lora_alpha = float(training_config.get("lora_alpha", lora_rank))
    lora_scale = lora_alpha / lora_rank if lora_rank > 0 else 1.0

    lora_a_roots = {
        name.removesuffix(".lora_a.weight")
        for name in state
        if name.startswith("backbone.") and name.endswith(".lora_a.weight")
    }
    lora_b_roots = {
        name.removesuffix(".lora_b.weight")
        for name in state
        if name.startswith("backbone.") and name.endswith(".lora_b.weight")
    }
    if lora_a_roots != lora_b_roots:
        missing_a = sorted(lora_b_roots - lora_a_roots)
        missing_b = sorted(lora_a_roots - lora_b_roots)
        raise ValueError(
            "Incomplete LoRA pairs: "
            f"missing lora_a={missing_a}, missing lora_b={missing_b}"
        )

    exported: dict[str, torch.Tensor] = {}
    merged_roots: set[str] = set()
    for name, tensor in state.items():
        if not name.startswith("backbone."):
            continue
        relative_name = name.removeprefix("backbone.")
        layer_index = _layer_index(relative_name)
        if layer_index is not None and layer_index >= stop_layer:
            continue
        if (
            layer_index in pruned_layers
            and ".self_attn." in relative_name
        ):
            continue
        if name.endswith((".lora_a.weight", ".lora_b.weight")):
            continue

        if name.endswith(".base_layer.weight"):
            root = name.removesuffix(".base_layer.weight")
            if root not in lora_a_roots:
                raise ValueError(f"Missing LoRA tensors for wrapped weight {name}")
            base = tensor.float()
            update = state[f"{root}.lora_b.weight"].float() @ state[
                f"{root}.lora_a.weight"
            ].float()
            merged = (base + lora_scale * update).to(tensor.dtype)
            target_name = relative_name.replace(".base_layer.weight", ".weight")
            exported[f"model.{target_name}"] = merged.contiguous()
            merged_roots.add(root)
        elif ".base_layer." in name:
            target_name = relative_name.replace(".base_layer.", ".")
            exported[f"model.{target_name}"] = tensor.contiguous()
        else:
            exported[f"model.{relative_name}"] = tensor.contiguous()

    if merged_roots != lora_a_roots:
        unmerged = sorted(lora_a_roots - merged_roots)
        raise ValueError(f"LoRA tensors were not merged: {unmerged}")
    return exported, len(merged_roots)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--base-model",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    training_config = json.loads(
        (args.checkpoint_dir / "model_config.json").read_text(encoding="utf-8")
    )
    required = {
        "use_multi_layer_fusion": False,
        "last_layer_adapter_type": "gated",
        "attention_type": "full",
        "num_fusion_layers": 1,
        "compression_head_type": "crf",
    }
    for key, expected in required.items():
        actual = training_config.get(key)
        if actual != expected:
            raise ValueError(f"{key} must be {expected!r}, got {actual!r}")
    activation = str(training_config["last_layer_activation"])
    if activation not in {"silu", "polynorm"}:
        raise ValueError(
            "last_layer_activation must be 'silu' or 'polynorm', "
            f"got {activation!r}"
        )

    stop_layer = int(training_config["backbone_stop_layer"])
    if stop_layer <= 0:
        raise ValueError("A positive backbone_stop_layer is required")
    base_model = args.base_model
    if base_model is None:
        configured_model = training_config.get("model_name")
        base_model = (
            Path(configured_model)
            if configured_model
            else Path(".artifacts/models/Qwen2.5-Coder-0.5B")
        )

    state = torch.load(
        args.checkpoint_dir / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    answer_token_ids = torch.tensor(
        [
            tokenizer.convert_tokens_to_ids("no"),
            tokenizer.convert_tokens_to_ids("yes"),
        ],
        dtype=torch.long,
    )

    exported, merged_lora_modules = export_backbone(state, training_config)
    for name, tensor in state.items():
        if name.startswith(
            (
                "last_layer_expansion.",
                "fusion_layers.",
                "fusion_norms.",
                "compression_head.feature_extractor.",
            )
        ):
            exported[f"pooler.{name}"] = tensor.contiguous()

    word_embeddings = state["word_embeddings"]
    exported["pooler.score.weight"] = word_embeddings.index_select(
        0, answer_token_ids
    ).contiguous()

    base_config = json.loads(
        (base_model / "config.json").read_text(encoding="utf-8")
    )
    pruned_attention_layers = [
        int(layer)
        for layer in training_config.get("pruned_attention_layers", [])
    ]
    base_config.update(
        {
            "architectures": ["SwePrunerVllmForTokenClassification"],
            "num_hidden_layers": stop_layer,
            "max_window_layers": min(
                int(base_config.get("max_window_layers", stop_layer)),
                stop_layer,
            ),
            "torch_dtype": "float16",
            "num_labels": 3,
            "problem_type": "regression",
            "io_processor_plugin": "swe_pruner",
            "swe_pruner": {
                "bottleneck": int(training_config["bottleneck"]),
                "dropout": float(training_config["dropout"]),
                "num_fusion_layers": int(training_config["num_fusion_layers"]),
                "num_heads": int(training_config["num_heads"]),
                "last_layer_expansion_size": int(
                    training_config["last_layer_expansion_size"]
                ),
                "last_layer_adapter_type": training_config[
                    "last_layer_adapter_type"
                ],
                "last_layer_activation": training_config[
                    "last_layer_activation"
                ],
                "backbone_stop_layer": stop_layer,
                "pruned_attention_layers": pruned_attention_layers,
                "attention_type": training_config["attention_type"],
                "input_format": training_config.get(
                    "input_format",
                    "qwen_chat",
                ),
                "lora_merged": merged_lora_modules > 0,
                "output_columns": [
                    "prune_emission",
                    "keep_emission",
                    "document_log_probability",
                ],
            },
        }
    )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "config.json").write_text(
        json.dumps(base_config, indent=2) + "\n",
        encoding="utf-8",
    )
    save_file(
        exported,
        args.output_dir / "model.safetensors",
        metadata={"format": "pt"},
    )
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "export_manifest.json").write_text(
        json.dumps(
            {
                "source_checkpoint": str(args.checkpoint_dir.resolve()),
                "base_model": str(base_model.resolve()),
                "architecture": "SwePrunerVllmForTokenClassification",
                "merged_lora_modules": merged_lora_modules,
                "pruned_attention_layers": pruned_attention_layers,
                "input_format": training_config.get(
                    "input_format",
                    "qwen_chat",
                ),
                "output_contract": {
                    "token_keep_probability": "softmax(columns[0:2])[1]",
                    "document_score": "exp(last_token_column_2)",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Exported native vLLM checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
