"""Native vLLM model for the layer-18 SWE-Pruner checkpoint.

The Qwen backbone runs through vLLM. The trained sequence-wide fusion head
runs in a custom token-classification pooler after vLLM has assembled each
complete prompt's hidden states, so chunked prefill remains safe.
"""

from collections.abc import Iterable, Set

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler import AllPool, Pooler
from vllm.model_executor.models.interfaces_base import default_pooling_type
from vllm.model_executor.models.qwen3 import Qwen3Model
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix
from vllm.sequence import IntermediateTensors
from vllm.tasks import PoolingTask
from vllm.v1.outputs import PoolerOutput
from vllm.v1.pool.metadata import PoolingMetadata


class GatedExpansion(nn.Module):
    """The exact trained SiLU-gated 1024 -> 2432 projection."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(
            input_dim,
            output_dim * 2,
            dtype=torch.float32,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        value, gate = self.projection(hidden_states).chunk(2, dim=-1)
        return value * F.silu(gate)


class CRFEmissionHead(nn.Module):
    """The inference portion of the trained CRF compression head.

    Existing SWE-Pruner serving uses the difference between the two CRF
    emission logits. CRF transition parameters are training-only for that
    serving behavior and therefore are not included here.
    """

    def __init__(self, input_dim: int, bottleneck: int, dropout: float) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.LayerNorm(input_dim, dtype=torch.float32),
            nn.Linear(input_dim, bottleneck, dtype=torch.float32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, 2, dtype=torch.float32),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(hidden_states)


class SwePrunerFusionPooler(Pooler):
    """Apply the trained bidirectional fusion path to full prompt states.

    Each returned token has three raw values:

    - columns 0 and 1: CRF prune/keep emission logits;
    - column 2: the document ``log P(yes)`` repeated for every token.

    Repeating the document score keeps the token-classification output
    rectangular. The HTTP wrapper reads it from the final token.
    """

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        swe_config = config.swe_pruner

        hidden_size = int(config.hidden_size)
        fusion_size = int(swe_config["last_layer_expansion_size"])
        num_heads = int(swe_config["num_heads"])
        bottleneck = int(swe_config["bottleneck"])
        dropout = float(swe_config["dropout"])

        if swe_config["last_layer_adapter_type"] != "gated":
            raise ValueError("Only the trained gated adapter is supported")
        if swe_config["last_layer_activation"] != "silu":
            raise ValueError("Only the trained SiLU activation is supported")
        if swe_config["attention_type"] != "full":
            raise ValueError("Only the trained full-attention head is supported")
        if int(swe_config["num_fusion_layers"]) != 1:
            raise ValueError("This checkpoint requires exactly one fusion layer")

        self.pooling = AllPool()
        self.last_layer_expansion = GatedExpansion(hidden_size, fusion_size)
        self.fusion_layers = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=fusion_size,
                    num_heads=num_heads,
                    batch_first=True,
                    dropout=0.0,
                    dtype=torch.float32,
                )
            ]
        )
        self.fusion_norms = nn.ModuleList(
            [nn.LayerNorm(fusion_size, dtype=torch.float32)]
        )
        self.compression_head = CRFEmissionHead(
            fusion_size,
            bottleneck,
            dropout,
        )
        self.score = nn.Linear(hidden_size, 2, bias=False, dtype=torch.float32)
        self.backbone_dtype = vllm_config.model_config.dtype

    def get_supported_tasks(self) -> Set[PoolingTask]:
        return {"plugin", "token_classify"}

    def _run_finished(
        self,
        sequences: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        lengths = torch.tensor(
            [sequence.shape[0] for sequence in sequences],
            dtype=torch.long,
            device=sequences[0].device,
        )
        padded = pad_sequence(sequences, batch_first=True).float()
        positions = torch.arange(padded.shape[1], device=padded.device)
        key_padding_mask = positions.unsqueeze(0) >= lengths.unsqueeze(1)

        device_type = padded.device.type
        autocast_enabled = device_type == "cuda"
        with torch.autocast(
            device_type=device_type,
            dtype=self.backbone_dtype,
            enabled=autocast_enabled,
        ):
            expanded = self.last_layer_expansion(padded)
            attention_output, _ = self.fusion_layers[0](
                expanded,
                expanded,
                expanded,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            fused = self.fusion_norms[0](attention_output + expanded)
            emissions = self.compression_head(fused)

            batch_indices = torch.arange(len(sequences), device=padded.device)
            last_hidden = padded[batch_indices, lengths - 1]
            score_log_probs = F.log_softmax(self.score(last_hidden), dim=-1)[:, 1]

        outputs: list[torch.Tensor] = []
        for index, length in enumerate(lengths.tolist()):
            document_score = score_log_probs[index].expand(length, 1)
            outputs.append(
                torch.cat((emissions[index, :length], document_score), dim=-1)
            )
        return outputs

    def forward(
        self,
        hidden_states: torch.Tensor,
        pooling_metadata: PoolingMetadata,
    ) -> PoolerOutput:
        sequences = self.pooling(hidden_states, pooling_metadata)
        output: PoolerOutput = [None] * len(sequences)
        finished_indices = [
            index for index, sequence in enumerate(sequences) if sequence is not None
        ]
        if not finished_indices:
            return output

        finished = [sequences[index] for index in finished_indices]
        for index, scores in zip(finished_indices, self._run_finished(finished)):
            output[index] = scores
        return output


@default_pooling_type("ALL")
class SwePrunerVllmForTokenClassification(nn.Module):
    """Qwen3 layer-18 backbone plus the native SWE-Pruner fusion pooler."""

    is_pooling_model = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.model = Qwen3Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        self.pooler = SwePrunerFusionPooler(vllm_config)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
        )

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        return AutoWeightsLoader(self).load_weights(weights)
