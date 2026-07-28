"""Evaluate a reproduced checkpoint against the released SWE-Pruner model."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default=".artifacts/data/swe-pruner-training-dataset-py.jsonl",
    )
    parser.add_argument(
        "--reproduced",
        default="llm_experiments/swe-pruner-py-1gpu-online/inference-model",
    )
    parser.add_argument(
        "--reference",
        default=".artifacts/models/code-pruner-reference",
    )
    parser.add_argument(
        "--output",
        default="llm_experiments/swe-pruner-py-1gpu-online/"
        "reference_comparison.json",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-split", type=float, default=0.9)
    parser.add_argument(
        "--models",
        choices=("both", "released", "reproduced"),
        default="both",
        help="Select which checkpoint(s) to evaluate.",
    )
    parser.add_argument(
        "--instruction",
        default="Given a query, judge if the document(code) is related to query.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "swe-pruner" / "src"))
    from swe_pruner.swepruner import SwePrunerForCodeCompression
    from train.train_llm.train import (
        CodePruneDataset,
        DictData,
        EffectiveBatchSampler,
        collate_fn,
        evaluate,
        load_model_from_checkpoint,
    )

    with open(args.dataset, encoding="utf-8") as handle:
        data = [DictData(**json.loads(line)) for line in handle]

    reproduced_path = Path(args.reproduced)
    training_config_path = reproduced_path / "model_config.json"
    training_checkpoint_path = reproduced_path / "best_model.pt"
    is_training_checkpoint = (
        training_config_path.is_file() and training_checkpoint_path.is_file()
    )
    if is_training_checkpoint:
        training_config = json.loads(training_config_path.read_text(encoding="utf-8"))
        reproduced_base_model = training_config["model_name"]
        tokenizer = AutoTokenizer.from_pretrained(reproduced_base_model)
    else:
        reproduced_base_model = None
        tokenizer = AutoTokenizer.from_pretrained(args.reproduced)
    dataset = CodePruneDataset(
        data,
        tokenizer,
        max_length=8192,
        instruction=args.instruction,
        compute_class_ratio=False,
        dynamic_padding=True,
    )
    train_size = int(len(dataset) * args.train_split)
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(args.seed)
    ).tolist()
    validation_indices = indices[train_size:]
    if args.max_validation_samples is not None:
        validation_indices = validation_indices[: args.max_validation_samples]

    input_lengths = dataset.compute_input_lengths()
    validation_lengths = [input_lengths[index] for index in validation_indices]
    validation_subset = Subset(dataset, validation_indices)
    batch_sampler = EffectiveBatchSampler(
        validation_lengths,
        effective_batch_size=128,
        max_tokens_per_microbatch=240_000,
        max_examples_per_microbatch=args.batch_size,
        seed=args.seed,
        max_attention_elements_per_microbatch=64_000_000,
        shuffle=False,
    )
    loader = DataLoader(
        validation_subset,
        batch_sampler=batch_sampler,
        collate_fn=partial(
            collate_fn,
            pad_token_id=tokenizer.pad_token_id,
            pad_to_multiple_of=8,
        ),
        num_workers=2,
    )
    device = torch.device("cuda")
    results = {}
    selected_models = (
        ("released", args.reference),
        ("reproduced", args.reproduced),
    )
    if args.models != "both":
        selected_models = tuple(
            item for item in selected_models if item[0] == args.models
        )
    for name, path in selected_models:
        print(f"\nEvaluating {name}: {path}")
        wrapper = None
        if name == "reproduced" and is_training_checkpoint:
            model = load_model_from_checkpoint(
                checkpoint_path=path,
                model_name=reproduced_base_model,
                tokenizer=tokenizer,
                device=device,
            )
        else:
            wrapper = SwePrunerForCodeCompression.from_pretrained(path)
            model = wrapper.model.to(device).eval()
            # Released checkpoints predate these runtime-only attributes used
            # by the current evaluator. Their fusion layer is full attention
            # and the released backbone is evaluated under FP16 autocast.
            if not hasattr(model, "attention_type"):
                model.attention_type = "full"
            if not hasattr(model, "backbone_dtype"):
                model.backbone_dtype = torch.float16
        metrics = evaluate(
            model,
            loader,
            threshold=0.5,
            lambda_score=0.05,
            device=device,
            compression_loss_type="focal",
            focal_alpha=0.40173068238682824,
            focal_gamma=2.0,
        )
        results[name] = metrics
        print(json.dumps(metrics, indent=2))
        del model, wrapper
        torch.cuda.empty_cache()

    if "released" in results and "reproduced" in results:
        results["delta_reproduced_minus_released"] = {
            key: results["reproduced"][key] - results["released"][key]
            for key in (
                "loss",
                "compress_loss",
                "score_loss",
                "accuracy",
                "precision",
                "recall",
                "f1",
            )
        }
    results["validation_samples"] = len(validation_indices)
    results["validation_seed"] = args.seed
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved comparison to {output}")


if __name__ == "__main__":
    main()
