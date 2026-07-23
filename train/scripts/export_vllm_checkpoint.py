"""Export a trained layer-stop checkpoint as a native vLLM pooling model."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--base-model",
        type=Path,
        default=Path(".artifacts/models/Qwen3-Reranker-0.6B"),
    )
    args = parser.parse_args()

    training_config = json.loads(
        (args.checkpoint_dir / "model_config.json").read_text(encoding="utf-8")
    )
    required = {
        "use_multi_layer_fusion": False,
        "last_layer_adapter_type": "gated",
        "last_layer_activation": "silu",
        "attention_type": "full",
        "num_fusion_layers": 1,
        "compression_head_type": "crf",
    }
    for key, expected in required.items():
        actual = training_config.get(key)
        if actual != expected:
            raise ValueError(f"{key} must be {expected!r}, got {actual!r}")

    stop_layer = int(training_config["backbone_stop_layer"])
    if stop_layer <= 0:
        raise ValueError("A positive backbone_stop_layer is required")

    state = torch.load(
        args.checkpoint_dir / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    answer_token_ids = torch.tensor(
        [
            tokenizer.convert_tokens_to_ids("no"),
            tokenizer.convert_tokens_to_ids("yes"),
        ],
        dtype=torch.long,
    )

    exported: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        if name.startswith("backbone."):
            exported[f"model.{name.removeprefix('backbone.')}"] = (
                tensor.contiguous()
            )
        elif name.startswith(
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
        (args.base_model / "config.json").read_text(encoding="utf-8")
    )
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
                "attention_type": training_config["attention_type"],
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
                "base_model": str(args.base_model.resolve()),
                "architecture": "SwePrunerVllmForTokenClassification",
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
