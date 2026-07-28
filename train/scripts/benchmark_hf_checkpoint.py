"""Benchmark a training checkpoint through the legacy Hugging Face path."""

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
from pathlib import Path
from threading import Lock
from typing import Any

import torch
from transformers import AutoTokenizer


INSTRUCTION = "Given a query, judge if the document(code) is related to query."
PLAIN_PREFIX = (
    "Code relevance and pruning task. Identify the code tokens "
    "and lines needed for the query, then judge whether the "
    "document contains useful code.\n"
)
PLAIN_SUFFIX = '\n<Answer; only "yes" or "no">:'
QWEN_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements '
    'based on the Query and the Instruct provided. Note that the answer can '
    'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction + 0.5))
    return ordered[index]


class HuggingFaceCheckpointBackend:
    """Synchronous single-model backend matching the legacy HTTP server."""

    def __init__(self, checkpoint_dir: Path, max_length: int) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(repo_root))
        sys.path.insert(0, str(repo_root / "swe-pruner" / "src"))
        from train.train_llm.train import load_model_from_checkpoint

        config = json.loads(
            (checkpoint_dir / "model_config.json").read_text(encoding="utf-8")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
        self.model = load_model_from_checkpoint(
            checkpoint_path=str(checkpoint_dir),
            model_name=config["model_name"],
            tokenizer=self.tokenizer,
            device=torch.device("cuda"),
        )
        self.dtype = self.model.backbone_dtype
        self.max_length = max_length
        input_format = config.get("input_format", "qwen_chat")
        if input_format == "plain_pruner":
            prefix, suffix = PLAIN_PREFIX, PLAIN_SUFFIX
        elif input_format == "qwen_chat":
            prefix, suffix = QWEN_PREFIX, QWEN_SUFFIX
        else:
            raise ValueError(f"Unsupported benchmark input format: {input_format}")
        self.prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        self.lock = Lock()

    def _encode(self, row: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        query = f"<Instruct>: {INSTRUCTION}\n<Query>: {row['query']}\n<Document>: "
        query_ids = self.tokenizer.encode(query, add_special_tokens=False)
        code_ids = self.tokenizer.encode(row["code"], add_special_tokens=False)
        available = (
            self.max_length
            - len(self.prefix_ids)
            - len(query_ids)
            - len(self.suffix_ids)
        )
        if available < 0:
            raise ValueError("Query exceeds the configured model length")
        code_ids = code_ids[:available]
        input_ids = self.prefix_ids + query_ids + code_ids + self.suffix_ids
        pad_length = self.max_length - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * pad_length
        input_ids.extend([self.tokenizer.pad_token_id] * pad_length)
        return (
            torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
            torch.tensor(attention_mask, dtype=torch.long).unsqueeze(0),
        )

    def request(self, row: dict[str, Any]) -> float:
        started = time.perf_counter()
        # The existing async Hugging Face endpoint invokes its synchronous
        # prune method on the event-loop thread, serializing whole requests.
        with self.lock:
            input_ids, attention_mask = self._encode(row)
            input_ids = input_ids.cuda(non_blocking=True)
            attention_mask = attention_mask.cuda(non_blocking=True)
            with torch.inference_mode(), torch.autocast(
                "cuda",
                dtype=self.dtype,
            ):
                output = self.model(input_ids, attention_mask)
            # Match serving's device-to-host token-score materialization.
            torch.sigmoid(output["token_logits"]).float().cpu().tolist()
            torch.exp(output["score_logits"]).float().cpu().tolist()
        return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("eval_file", type=Path)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args()

    selected = [
        json.loads(line)
        for line in args.eval_file.read_text(encoding="utf-8").splitlines()
        if line
    ][: args.samples]
    if not selected:
        raise ValueError("The evaluation file contains no samples")
    rows = [selected[index % len(selected)] for index in range(args.requests)]

    backend = HuggingFaceCheckpointBackend(
        args.checkpoint_dir,
        args.max_model_len,
    )
    for row in rows[: args.warmup]:
        backend.request(row)

    run_results = []
    for _ in range(args.runs):
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.concurrency
        ) as pool:
            latencies = list(pool.map(backend.request, rows))
        wall_time = time.perf_counter() - started
        run_results.append(
            {
                "wall_s": wall_time,
                "requests_per_s": len(rows) / wall_time,
                "latency_mean_ms": statistics.fmean(latencies) * 1000,
                "latency_p50_ms": percentile(latencies, 0.50) * 1000,
                "latency_p95_ms": percentile(latencies, 0.95) * 1000,
            }
        )
    print(
        json.dumps(
            {
                "samples": len(selected),
                "requests": len(rows),
                "concurrency": args.concurrency,
                "runs": run_results,
                "median_requests_per_s": statistics.median(
                    result["requests_per_s"] for result in run_results
                ),
                "max_model_len": args.max_model_len,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
