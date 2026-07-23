"""Validate and fingerprint the released SWE-Pruner training JSONL."""

import argparse
import hashlib
import json
from pathlib import Path


REQUIRED_FIELDS = {"query", "code", "kept_frags", "score"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--expected-rows", type=int, default=61_184)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--strict-line-indices", action="store_true")
    args = parser.parse_args()

    digest = hashlib.sha256()
    rows = 0
    positive_lines = 0
    invalid_kept_indices = 0
    code_lines = 0

    with args.dataset.open("rb") as raw:
        for line_number, raw_line in enumerate(raw, start=1):
            digest.update(raw_line)
            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error

            missing = REQUIRED_FIELDS - item.keys()
            if missing:
                raise ValueError(f"Line {line_number} is missing fields: {sorted(missing)}")
            if not isinstance(item["query"], str) or not item["query"].strip():
                raise ValueError(f"Line {line_number} has an empty query")
            if not isinstance(item["code"], str) or not item["code"]:
                raise ValueError(f"Line {line_number} has empty code")
            if not isinstance(item["kept_frags"], list):
                raise ValueError(f"Line {line_number} kept_frags is not a list")
            if not isinstance(item["score"], (int, float)) or not 0 <= item["score"] <= 1:
                raise ValueError(f"Line {line_number} has score outside [0, 1]")

            line_count = len(item["code"].splitlines())
            invalid_indices = [
                index
                for index in item["kept_frags"]
                if not isinstance(index, int) or index < 1 or index > line_count
            ]
            if invalid_indices and args.strict_line_indices:
                raise ValueError(
                    f"Line {line_number} has kept_frags outside 1..{line_count}: "
                    f"{invalid_indices[:10]}"
                )
            if len(set(item["kept_frags"])) != len(item["kept_frags"]):
                raise ValueError(f"Line {line_number} has duplicate kept_frags")

            rows += 1
            invalid_kept_indices += len(invalid_indices)
            positive_lines += len(item["kept_frags"]) - len(invalid_indices)
            code_lines += line_count

    if rows != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} rows, found {rows}")

    manifest = {
        "path": str(args.dataset.resolve()),
        "bytes": args.dataset.stat().st_size,
        "sha256": digest.hexdigest(),
        "rows": rows,
        "code_lines": code_lines,
        "kept_lines": positive_lines,
        "kept_line_ratio": positive_lines / code_lines,
        "invalid_kept_indices_ignored_by_trainer": invalid_kept_indices,
    }
    output = json.dumps(manifest, indent=2)
    print(output)
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(f"{output}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
