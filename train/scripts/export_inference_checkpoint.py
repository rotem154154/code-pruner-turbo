"""Convert a training ``best_model.pt`` into the inference package format."""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--base-model",
        default=".artifacts/models/Qwen3-Reranker-0.6B",
    )
    parser.add_argument(
        "--portable-base-model-name",
        default="Qwen/Qwen3-Reranker-0.6B",
    )
    args = parser.parse_args()

    source_root = Path(__file__).resolve().parents[2] / "swe-pruner" / "src"
    sys.path.insert(0, str(source_root))
    from swe_pruner.configuration import SwePrunerConfig
    from swe_pruner.swepruner import SwePrunerForCodeCompression

    training_config = json.loads(
        (args.checkpoint_dir / "model_config.json").read_text(encoding="utf-8")
    )
    config = SwePrunerConfig(
        backbone_model_name_or_path=args.base_model,
        bottleneck=training_config["bottleneck"],
        dropout=training_config["dropout"],
        num_fusion_layers=training_config["num_fusion_layers"],
        num_heads=training_config["num_heads"],
        use_multi_layer_fusion=training_config["use_multi_layer_fusion"],
        early_layer_ratio=training_config["early_layer_ratio"],
        middle_layer_ratio=training_config["middle_layer_ratio"],
        compression_head_type=training_config["compression_head_type"],
        compression_loss_type=training_config["compression_loss_type"],
        torch_dtype="bfloat16",
    )
    model = SwePrunerForCodeCompression(config)
    state = torch.load(
        args.checkpoint_dir / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    state.pop("word_embeddings", None)
    incompatible = model.model.load_state_dict(state, strict=False)
    allowed_missing = {"embedding_layer.weight"}
    unexpected = set(incompatible.unexpected_keys)
    missing = set(incompatible.missing_keys) - allowed_missing
    if unexpected or missing:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )

    model.config.backbone_model_name_or_path = args.portable_base_model_name
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Exported inference checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
