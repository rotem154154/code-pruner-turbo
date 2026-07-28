"""Compare a running vLLM SWE-Pruner server with saved HF eval outputs."""

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * fraction + 0.5))
    return ordered[index]


def request_pruning(
    url: str,
    row: dict[str, Any],
    timeout: float,
) -> tuple[dict[str, Any], float]:
    payload = json.dumps(
        {
            "query": row["query"],
            "code": row["code"],
            "threshold": 0.5,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"content-type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        output = json.load(response)
    return output, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "eval_file",
        type=Path,
        help="eval_with_token_scores.jsonl produced by training",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/prune",
    )
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument(
        "--requests",
        type=int,
        help="Total requests to send, cycling the selected samples as needed",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.eval_file.read_text(encoding="utf-8").splitlines()
        if line
    ][: args.samples]
    if not rows:
        raise ValueError("The evaluation file contains no samples")
    if args.requests is not None:
        if args.requests <= 0:
            raise ValueError("--requests must be positive")
        selected_rows = rows
        rows = [
            selected_rows[index % len(selected_rows)]
            for index in range(args.requests)
        ]

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.concurrency
    ) as pool:
        futures = [
            pool.submit(request_pruning, args.url, row, args.timeout)
            for row in rows
        ]
        responses = [future.result() for future in futures]
    wall_time = time.perf_counter() - started

    probability_errors: list[float] = []
    score_errors: list[float] = []
    latencies: list[float] = []
    threshold_matches = 0
    token_count = 0
    token_string_mismatches = 0
    length_mismatches: list[list[int]] = []
    model_input_tokens = 0

    for index, (row, (output, latency)) in enumerate(zip(rows, responses)):
        reference_tokens = row["token_scores"]
        output_tokens = output["token_scores"]
        if len(reference_tokens) != len(output_tokens):
            length_mismatches.append(
                [index, len(reference_tokens), len(output_tokens)]
            )

        for (reference_token, reference_score), (
            output_token,
            output_score,
        ) in zip(reference_tokens, output_tokens):
            token_string_mismatches += reference_token != output_token
            reference_score = float(reference_score)
            output_score = float(output_score)
            probability_errors.append(abs(reference_score - output_score))
            threshold_matches += (reference_score >= 0.5) == (
                output_score >= 0.5
            )
            token_count += 1

        score_errors.append(
            abs(float(row["predicted_score"]) - float(output["score"]))
        )
        model_input_tokens += int(output["model_input_token_cnt"])
        latencies.append(latency)

    report = {
        "samples": len(rows),
        "tokens": token_count,
        "length_mismatches": length_mismatches,
        "token_string_mismatches": token_string_mismatches,
        "token_probability_mae": statistics.fmean(probability_errors),
        "token_probability_p99_abs": percentile(probability_errors, 0.99),
        "token_probability_max_abs": max(probability_errors),
        "threshold_agreement": threshold_matches / token_count,
        "changed_threshold_decisions": token_count - threshold_matches,
        "document_score_mae": statistics.fmean(score_errors),
        "document_score_max_abs": max(score_errors),
        "concurrency": args.concurrency,
        "wall_s": wall_time,
        "requests_per_s": len(rows) / wall_time,
        "model_input_tokens_per_s": model_input_tokens / wall_time,
        "latency_p50_ms": percentile(latencies, 0.50) * 1000,
        "latency_p95_ms": percentile(latencies, 0.95) * 1000,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
