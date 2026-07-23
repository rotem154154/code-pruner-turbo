"""Register the native SWE-Pruner pooling model with vLLM."""


def register() -> None:
    """vLLM general-plugin entry point.

    Use a lazy class reference so importing the plugin does not initialize
    PyTorch or CUDA in vLLM's parent process.
    """

    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "SwePrunerVllmForTokenClassification",
        "swe_pruner.vllm_model:SwePrunerVllmForTokenClassification",
    )
