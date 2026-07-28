"""SWE-Pruner request/response processing inside the vLLM API server."""

from dataclasses import dataclass
from threading import Lock
from typing import Any, Sequence

import torch
from transformers import AutoTokenizer
from vllm import PoolingParams
from vllm.config import VllmConfig
from vllm.entrypoints.pooling.pooling.protocol import (
    IOProcessorRequest,
    IOProcessorResponse,
)
from vllm.inputs.data import TokensPrompt
from vllm.outputs import PoolingRequestOutput
from vllm.plugins.io_processors.interface import IOProcessor

from .prune_wrapper import (
    PruneRequest,
    aggregate_token_scores_to_lines,
    estimate_token_count,
    format_instruction,
    merge_token_scores_from_chunks,
    prune_code_lines,
    split_code_into_chunks,
)

QWEN_CHAT_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements '
    'based on the Query and the Instruct provided. Note that the answer can '
    'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
QWEN_CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PLAIN_PRUNER_PREFIX = (
    "Code relevance and pruning task. Identify the code tokens "
    "and lines needed for the query, then judge whether the "
    "document contains useful code.\n"
)
PLAIN_PRUNER_SUFFIX = '\n<Answer; only "yes" or "no">:'
INSTRUCTION = "Given a query, judge if the document(code) is related to query."
MIN_CODE_TOKENS = 100


@dataclass
class ChunkMetadata:
    prompt_token_ids: list[int]
    code_token_ids: list[int]
    code_offsets: list[tuple[int, int]]
    doc_start: int
    doc_end: int
    start_char: int
    end_char: int


@dataclass
class PendingRequest:
    request: PruneRequest
    code_token_count: int
    model_input_token_count: int
    chunks: list[ChunkMetadata]
    skip_response: dict[str, Any] | None = None


def register() -> str:
    """Return the IO processor class name to vLLM's plugin loader."""

    return "swe_pruner.vllm_io_processor.SwePrunerIOProcessor"


class SwePrunerIOProcessor(IOProcessor[PruneRequest, dict[str, Any]]):
    """Convert ``{"query", "code", ...}`` requests into native vLLM prompts."""

    def __init__(self, vllm_config: VllmConfig):
        super().__init__(vllm_config)
        tokenizer_path = vllm_config.model_config.tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.max_length = int(vllm_config.model_config.max_model_len)
        hf_config = vllm_config.model_config.hf_config
        swe_config = getattr(hf_config, "swe_pruner", {})
        input_format = str(swe_config.get("input_format", "qwen_chat"))
        if input_format == "plain_pruner":
            prefix = PLAIN_PRUNER_PREFIX
            suffix = PLAIN_PRUNER_SUFFIX
        elif input_format == "qwen_chat":
            prefix = QWEN_CHAT_PREFIX
            suffix = QWEN_CHAT_SUFFIX
        else:
            raise ValueError(
                f"Unsupported SWE-Pruner vLLM input format: {input_format}"
            )
        self.prefix_tokens = self.tokenizer.encode(
            prefix,
            add_special_tokens=False,
        )
        self.suffix_tokens = self.tokenizer.encode(
            suffix,
            add_special_tokens=False,
        )
        self._pending: dict[str, PendingRequest] = {}
        self._lock = Lock()

    def parse_request(self, request: IOProcessorRequest) -> PruneRequest:
        return PruneRequest.model_validate(request.data)

    def _build_chunk(
        self,
        query: str,
        code: str,
        start_char: int,
        end_char: int,
    ) -> ChunkMetadata:
        formatted_query = format_instruction(INSTRUCTION, query)
        query_ids = self.tokenizer.encode(
            formatted_query,
            add_special_tokens=False,
        )
        code_encoding = self.tokenizer(
            code,
            add_special_tokens=False,
            return_attention_mask=False,
            return_offsets_mapping=True,
        )
        code_ids = code_encoding["input_ids"]
        code_offsets = code_encoding["offset_mapping"]
        prompt_token_ids = (
            self.prefix_tokens + query_ids + code_ids + self.suffix_tokens
        )
        doc_start = len(self.prefix_tokens) + len(query_ids)
        return ChunkMetadata(
            prompt_token_ids=prompt_token_ids,
            code_token_ids=code_ids,
            code_offsets=code_offsets,
            doc_start=doc_start,
            doc_end=doc_start + len(code_ids),
            start_char=start_char,
            end_char=end_char,
        )

    def pre_process(
        self,
        prompt: PruneRequest,
        request_id: str | None = None,
        **kwargs,
    ) -> TokensPrompt | Sequence[TokensPrompt]:
        if request_id is None:
            raise ValueError("SWE-Pruner IO processing requires a request ID")

        formatted_query = format_instruction(INSTRUCTION, prompt.query)
        query_tokens = estimate_token_count(formatted_query, self.tokenizer)
        code_tokens = estimate_token_count(prompt.code, self.tokenizer)
        code_max_tokens = (
            self.max_length
            - len(self.prefix_tokens)
            - len(self.suffix_tokens)
            - query_tokens
        )

        if code_max_tokens < MIN_CODE_TOKENS:
            response = {
                "score": 0.0,
                "pruned_code": prompt.code,
                "token_scores": [],
                "kept_frags": list(range(1, len(prompt.code.splitlines()) + 1)),
                "origin_token_cnt": code_tokens,
                "left_token_cnt": code_tokens,
                "model_input_token_cnt": 0,
                "error_msg": (
                    "Query too long, insufficient space for code processing. "
                    f"Available code tokens: {code_max_tokens}, "
                    f"minimum required: {MIN_CODE_TOKENS}."
                ),
            }
            pending = PendingRequest(
                request=prompt,
                code_token_count=code_tokens,
                model_input_token_count=0,
                chunks=[],
                skip_response=response,
            )
            # vLLM requires at least one engine prompt. The result is discarded.
            engine_prompts = [
                TokensPrompt(prompt_token_ids=[self.tokenizer.eos_token_id])
            ]
        else:
            if code_tokens > code_max_tokens:
                chunks_with_spans = split_code_into_chunks(
                    prompt.code,
                    self.tokenizer,
                    chunk_max_tokens=code_max_tokens,
                    overlap_tokens=prompt.chunk_overlap_tokens,
                )
            else:
                chunks_with_spans = [(prompt.code, 0, len(prompt.code))]

            chunks = [
                self._build_chunk(
                    prompt.query,
                    chunk_text,
                    start_char,
                    end_char,
                )
                for chunk_text, start_char, end_char in chunks_with_spans
            ]
            pending = PendingRequest(
                request=prompt,
                code_token_count=code_tokens,
                model_input_token_count=sum(
                    len(chunk.prompt_token_ids) for chunk in chunks
                ),
                chunks=chunks,
            )
            engine_prompts = [
                TokensPrompt(prompt_token_ids=chunk.prompt_token_ids)
                for chunk in chunks
            ]

        with self._lock:
            self._pending[request_id] = pending
        return engine_prompts

    def validate_or_generate_params(
        self,
        params: PoolingParams | None = None,
    ) -> PoolingParams:
        return PoolingParams(
            task="plugin",
            use_activation=False,
            skip_reading_prefix_cache=True,
        )

    def post_process(
        self,
        model_output: Sequence[PoolingRequestOutput],
        request_id: str | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        if request_id is None:
            raise ValueError("SWE-Pruner IO processing requires a request ID")
        with self._lock:
            pending = self._pending.pop(request_id)

        if pending.skip_response is not None:
            return pending.skip_response
        if len(model_output) != len(pending.chunks):
            raise ValueError(
                f"Expected {len(pending.chunks)} chunk outputs, "
                f"received {len(model_output)}"
            )

        chunk_scores: list[float] = []
        chunk_results = []
        for output, chunk in zip(model_output, pending.chunks):
            data = output.outputs.data.float()
            if data.ndim != 2 or data.shape[1] != 3:
                raise ValueError(
                    f"Expected [tokens, 3] SWE-Pruner output, got {tuple(data.shape)}"
                )
            keep_probs = torch.softmax(data[:, :2], dim=-1)[:, 1]
            chunk_scores.append(float(torch.exp(data[-1, 2]).item()))

            code_token_scores = [
                (
                    self.tokenizer.convert_ids_to_tokens(token_id),
                    float(keep_probs[position].item()),
                )
                for token_id, position in zip(
                    chunk.code_token_ids,
                    range(chunk.doc_start, chunk.doc_end),
                )
            ]
            chunk_results.append(
                (
                    code_token_scores,
                    chunk.code_offsets,
                    chunk.start_char,
                    chunk.end_char,
                )
            )

        if len(chunk_results) == 1:
            # Match the original HF serving path exactly for an unchunked
            # request. Some byte-level tokenizer tokens (for example, emoji)
            # legitimately share one character offset; the overlap merger
            # would otherwise collapse them into a single token.
            code_token_scores, code_token_offsets, _, _ = chunk_results[0]
        else:
            code_token_scores, code_token_offsets = merge_token_scores_from_chunks(
                pending.request.code,
                chunk_results,
            )
        line_scores = aggregate_token_scores_to_lines(
            pending.request.code,
            code_token_scores,
            code_token_offsets,
        )
        pruned_code, kept_frags = prune_code_lines(
            pending.request.code,
            line_scores,
            pending.request.threshold,
            pending.request.always_keep_first_frags,
        )
        return {
            "score": max(chunk_scores) if chunk_scores else 0.0,
            "pruned_code": pruned_code,
            "token_scores": [
                [token, score] for token, score in code_token_scores
            ],
            "kept_frags": kept_frags,
            "origin_token_cnt": pending.code_token_count,
            "left_token_cnt": estimate_token_count(pruned_code, self.tokenizer),
            "model_input_token_cnt": pending.model_input_token_count,
            "error_msg": None,
        }

    def output_to_response(
        self,
        plugin_output: dict[str, Any],
    ) -> IOProcessorResponse:
        return IOProcessorResponse(data=plugin_output)
