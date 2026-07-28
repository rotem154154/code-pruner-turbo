"""One-command native vLLM serving for Fast Code Pruner."""

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
from pathlib import Path

DEFAULT_MODEL = "irotem98/fast-code-pruner"
SUPPORTED_VLLM_VERSION = "0.13.0"


def _vllm_version() -> str | None:
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None


def _vllm_executable() -> str | None:
    sibling = Path(sys.executable).with_name("vllm")
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    return shutil.which("vllm")


def _vllm_command(args: argparse.Namespace, extra_args: list[str]) -> list[str]:
    executable = _vllm_executable()
    if executable is None:
        raise RuntimeError(
            'vLLM is not installed. Run: pip install "fast-code-pruner[vllm]"'
        )

    command = [
        executable,
        "serve",
        args.model,
        "--served-model-name",
        args.served_model_name,
        "--runner",
        "pooling",
        "--convert",
        "none",
        "--dtype",
        "float16",
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--no-enable-prefix-caching",
        "--disable-uvicorn-access-log",
        "--middleware",
        "swe_pruner.vllm_middleware.SwePrunerPruneMiddleware",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.enforce_eager:
        command.append("--enforce-eager")
    command.extend(extra_args)
    return command


def _serve(args: argparse.Namespace, extra_args: list[str]) -> None:
    installed_version = _vllm_version()
    if installed_version != SUPPORTED_VLLM_VERSION:
        raise RuntimeError(
            f"Fast Code Pruner requires vLLM {SUPPORTED_VLLM_VERSION}; "
            f"found {installed_version or 'not installed'}. Run: "
            'pip install "fast-code-pruner[vllm]"'
        )

    command = _vllm_command(args, extra_args)
    env = os.environ.copy()
    enabled_plugins = [
        plugin
        for plugin in env.get("VLLM_PLUGINS", "").split(",")
        if plugin
    ]
    if "swe_pruner" not in enabled_plugins:
        enabled_plugins.append("swe_pruner")
    env["VLLM_PLUGINS"] = ",".join(enabled_plugins)
    env["SWE_PRUNER_SERVED_MODEL_NAME"] = args.served_model_name

    if args.dry_run:
        print(
            json.dumps(
                {
                    "command": command,
                    "environment": {
                        "VLLM_PLUGINS": env["VLLM_PLUGINS"],
                        "SWE_PRUNER_SERVED_MODEL_NAME": env[
                            "SWE_PRUNER_SERVED_MODEL_NAME"
                        ],
                    },
                },
                indent=2,
            )
        )
        return

    os.execvpe(command[0], command, env)


def _doctor() -> int:
    version = _vllm_version()
    checks = {
        "python": sys.version.split()[0],
        "vllm": version,
        "vllm_supported": version == SUPPORTED_VLLM_VERSION,
        "vllm_executable": _vllm_executable(),
        "model_plugin": False,
        "io_processor_plugin": False,
    }
    entry_points = importlib.metadata.entry_points()
    checks["model_plugin"] = any(
        entry.name == "swe_pruner"
        for entry in entry_points.select(group="vllm.general_plugins")
    )
    checks["io_processor_plugin"] = any(
        entry.name == "swe_pruner"
        for entry in entry_points.select(group="vllm.io_processor_plugins")
    )
    print(json.dumps(checks, indent=2))
    return 0 if all(
        (
            checks["vllm_supported"],
            checks["vllm_executable"],
            checks["model_plugin"],
            checks["io_processor_plugin"],
        )
    ) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fast-code-pruner",
        description="Serve Fast Code Pruner with its native vLLM backend.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Start the pruning API")
    serve.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--served-model-name", default="fast-code-pruner")
    serve.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    serve.add_argument("--max-model-len", type=int, default=8192)
    serve.add_argument("--max-num-batched-tokens", type=int, default=16384)
    serve.add_argument("--max-num-seqs", type=int, default=64)
    serve.add_argument("--enforce-eager", action="store_true")
    serve.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved vLLM command without starting it",
    )

    subparsers.add_parser("doctor", help="Check the vLLM installation")
    return parser


def main() -> None:
    parser = build_parser()
    args, extra_args = parser.parse_known_args()
    try:
        if args.command == "doctor":
            if extra_args:
                parser.error(f"unrecognized arguments: {' '.join(extra_args)}")
            raise SystemExit(_doctor())
        _serve(args, extra_args)
    except RuntimeError as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
