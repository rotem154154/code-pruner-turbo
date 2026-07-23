import json
import math
import time
from contextlib import nullcontext
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple, Optional
from torch.utils.data import Dataset, DataLoader, Sampler, random_split
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from pydantic import BaseModel
from transformers import (
    AutoModel,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from torch.utils.tensorboard import SummaryWriter
import typer
from rich.console import Console
from tqdm import tqdm
import torchmetrics
import os

console = Console()


def setup_ddp():
    """Initialize DDP environment"""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    return rank, world_size, local_rank


def cleanup_ddp():
    """Clean up DDP"""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    """Check if current process is main process"""
    return rank == 0


class ResidualBlock(nn.Module):
    """单个残差块，用于深层MLP"""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4, dtype=torch.float32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim, dtype=torch.float32),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.ffn(self.norm(x))  # 残差连接


class ResidualMLP(nn.Module):
    """带残差连接的多层MLP，用于token分类"""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim, dtype=torch.float32)

        # 两个残差块
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout) for _ in range(2)]
        )

        self.output_proj = nn.Linear(hidden_dim, 1, dtype=torch.float32)
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        # x: [B, L, input_dim]
        x = self.norm(x)
        x = self.input_proj(x)  # [B, L, hidden_dim]

        for block in self.blocks:
            x = block(x)

        return self.output_proj(x)  # [B, L, 1]


class CRFLayer(nn.Module):
    """
    条件随机场(CRF)层，用于序列标注任务。

    CRF的优势：
    1. 考虑标签之间的依赖关系（转移概率）
    2. 全局最优解码（Viterbi算法）
    3. 避免不合理的标签序列

    对于二分类任务(0=prune, 1=keep)，CRF可以学习到：
    - 连续的"保留"区域更合理
    - 避免频繁的0-1交替
    """

    def __init__(self, num_tags: int = 2):
        """
        Args:
            num_tags: 标签数量，默认2（二分类：0=prune, 1=keep）
        """
        super().__init__()
        self.num_tags = num_tags

        # 转移矩阵: transitions[i, j] = 从标签j转移到标签i的分数
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))

        # 起始和结束的转移分数
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

        # 初始化转移矩阵（鼓励连续的相同标签）
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor = None,
        mask: torch.Tensor = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """
        计算CRF的负对数似然损失（用于训练）或最优标签序列（用于解码）

        Args:
            emissions: [B, L, num_tags] 发射分数（来自上游网络）
            tags: [B, L] 真实标签序列（训练时提供）
            mask: [B, L] 有效位置的mask（True表示有效）
            reduction: 'mean' | 'sum' | 'none'

        Returns:
            训练时: 负对数似然损失
            解码时: 最优标签序列
        """
        if tags is not None:
            # 训练模式：计算负对数似然
            return self._compute_loss(emissions, tags, mask, reduction)
        else:
            # 解码模式：Viterbi算法找最优路径
            return self._viterbi_decode(emissions, mask)

    def _compute_loss(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
        reduction: str,
    ) -> torch.Tensor:
        """计算CRF的负对数似然损失（归一化到每个token）"""
        # NLL = -log P(y|x) = log Z(x) - score(x, y)
        # 其中 Z(x) 是配分函数，score(x, y) 是真实路径的分数

        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.bool)

        # 计算真实路径分数
        gold_score = self._compute_score(emissions, tags, mask)

        # 计算配分函数（所有可能路径的分数之和的log）
        forward_score = self._compute_normalizer(emissions, mask)

        # 负对数似然
        nll = forward_score - gold_score

        # 【关键修改】按序列长度归一化，使loss与BCE/Focal Loss在数值上可比
        # 这样避免长序列产生过大的loss值
        seq_lengths = mask.sum(dim=1).float().clamp(min=1)  # [B]
        nll = nll / seq_lengths  # 每个token的平均NLL

        if reduction == "mean":
            return nll.mean()
        elif reduction == "sum":
            return nll.sum()
        else:
            return nll

    def _compute_score(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """计算给定标签序列的分数"""
        # CRF masks are prefix masks. Replace ignored labels before gather so
        # padded -100 labels never become invalid class indices.
        safe_tags = tags.masked_fill(~mask, 0)
        first_tags = safe_tags[:, 0]
        score = self.start_transitions[first_tags]
        score = score + emissions[:, 0].gather(
            1, first_tags.unsqueeze(1)
        ).squeeze(1)

        # The gold-path score has no recurrence, so calculate every token and
        # transition in one batched operation instead of launching one GPU
        # kernel per sequence position.
        if tags.size(1) > 1:
            current_tags = safe_tags[:, 1:]
            previous_tags = safe_tags[:, :-1]
            emit_scores = emissions[:, 1:].gather(
                2, current_tags.unsqueeze(-1)
            ).squeeze(-1)
            transition_scores = self.transitions[current_tags, previous_tags]
            score = score + (
                (emit_scores + transition_scores) * mask[:, 1:]
            ).sum(dim=1)

        sequence_lengths = mask.sum(dim=1).long().clamp(min=1)
        last_tags = safe_tags.gather(
            1, (sequence_lengths - 1).unsqueeze(1)
        ).squeeze(1)
        return score + self.end_transitions[last_tags]

    def _compute_normalizer(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """使用前向算法计算配分函数（log-space）"""
        batch_size, seq_len, _ = emissions.shape

        # 初始化：起始分数 + 第一个位置的发射分数
        # alpha[b, t] = log(sum over all paths ending at tag t at position 0)
        alpha = self.start_transitions + emissions[:, 0]  # [B, num_tags]

        for i in range(1, seq_len):
            # 发射分数: [B, num_tags]
            emit_score = emissions[:, i]

            # 转移分数: [num_tags, num_tags]
            # transitions[j, i] = 从i转移到j的分数
            trans_score = self.transitions

            # 计算新的alpha
            # alpha_new[j] = log sum_i exp(alpha[i] + trans[j,i] + emit[j])
            # 使用log-sum-exp trick避免数值溢出
            alpha_expanded = alpha.unsqueeze(1)  # [B, 1, num_tags]
            trans_expanded = trans_score.unsqueeze(0)  # [1, num_tags, num_tags]

            # [B, num_tags, num_tags]: 从每个前一状态到每个当前状态的分数
            scores = alpha_expanded + trans_expanded  # [B, num_tags, num_tags]
            alpha_new = torch.logsumexp(scores, dim=2) + emit_score  # [B, num_tags]

            # 只在有效位置更新
            alpha = torch.where(mask[:, i].unsqueeze(1), alpha_new, alpha)

        # 加上结束转移分数
        alpha += self.end_transitions

        # 最终配分函数
        return torch.logsumexp(alpha, dim=1)  # [B]

    def _viterbi_decode(
        self, emissions: torch.Tensor, mask: torch.Tensor = None
    ) -> torch.Tensor:
        """Viterbi解码：找到最优标签序列"""
        batch_size, seq_len, _ = emissions.shape

        if mask is None:
            mask = torch.ones(
                batch_size, seq_len, dtype=torch.bool, device=emissions.device
            )

        # 初始化
        viterbi_score = self.start_transitions + emissions[:, 0]  # [B, num_tags]
        backpointers = []

        for i in range(1, seq_len):
            emit_score = emissions[:, i]

            # 计算从所有前一状态转移到当前状态的分数
            # [B, num_tags, 1] + [1, num_tags, num_tags] = [B, num_tags, num_tags]
            scores = viterbi_score.unsqueeze(2) + self.transitions.unsqueeze(0)

            # 找最大值和对应的前一状态
            max_scores, best_tags = scores.max(dim=1)  # [B, num_tags]

            viterbi_score_new = max_scores + emit_score
            viterbi_score = torch.where(
                mask[:, i].unsqueeze(1), viterbi_score_new, viterbi_score
            )
            backpointers.append(best_tags)

        # 加上结束转移分数，找最优的最后一个标签
        viterbi_score += self.end_transitions
        best_last_tags = viterbi_score.argmax(dim=1)  # [B]

        # 回溯
        best_path = [best_last_tags]
        for bp in reversed(backpointers):
            best_path.append(bp.gather(1, best_path[-1].unsqueeze(1)).squeeze(1))

        # 反转得到正确顺序
        best_path = torch.stack(best_path[::-1], dim=1)  # [B, L]

        return best_path


class CRFCompressionHead(nn.Module):
    """
    结合MLP特征提取和CRF序列建模的压缩头

    结构：
    1. MLP: 将hidden states映射到2维发射分数
    2. CRF: 基于发射分数进行序列标注
    """

    def __init__(self, input_dim: int, bottleneck: int = 256, dropout: float = 0.1):
        super().__init__()

        # 特征提取MLP
        self.feature_extractor = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, bottleneck, dtype=torch.float32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, 2, dtype=torch.float32),  # 2类：prune/keep
        )

        # CRF层
        self.crf = CRFLayer(num_tags=2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播，返回发射分数（用于训练时计算loss）

        Args:
            x: [B, L, input_dim] hidden states
            mask: [B, L] 有效位置mask

        Returns:
            emissions: [B, L, 2] 发射分数
        """
        emissions = self.feature_extractor(x)  # [B, L, 2]
        return emissions

    def compute_loss(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """计算CRF损失"""
        return self.crf(emissions, tags, mask, reduction)

    def decode(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """解码：返回最优标签序列"""
        emissions = self.feature_extractor(x)
        return self.crf._viterbi_decode(emissions, mask)

    def get_probs(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取每个位置为正类（keep）的概率
        用于与MLP head的输出保持一致的接口

        Returns:
            probs: [B, L] 正类概率
        """
        emissions = self.feature_extractor(x)  # [B, L, 2]
        # 使用softmax将发射分数转为概率
        probs = F.softmax(emissions, dim=-1)[:, :, 1]  # [B, L]
        return probs


def apply_gated_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    """Apply one of the parameter-matched GLU gate activations."""

    if activation == "silu":
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x)
    if activation == "relu2":
        return F.relu(x).square()
    raise ValueError(f"Unknown gated activation: {activation}")


class GatedExpansion(nn.Module):
    """Expand a final-layer representation with a configurable gated projection."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        activation: str = "silu",
        pre_norm: bool = False,
    ):
        super().__init__()
        self.activation = activation
        self.norm = nn.RMSNorm(input_dim) if pre_norm else nn.Identity()
        self.projection = nn.Linear(
            input_dim, output_dim * 2, dtype=torch.float32
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.projection(self.norm(x))
        if self.activation != "silu":
            projected = projected.float()
        value, gate = projected.chunk(2, dim=-1)
        return value * apply_gated_activation(gate, self.activation)


class SwiGLUExpansion(GatedExpansion):
    """Backward-compatible name for the exact successful SwiGLU projector."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__(input_dim, output_dim, activation="silu")


class LatentMoEExpert(nn.Module):
    """SwiGLU expert operating in the compressed latent dimension."""

    def __init__(self, latent_dim: int, intermediate_dim: int):
        super().__init__()
        self.value = nn.Linear(
            latent_dim, intermediate_dim, bias=False, dtype=torch.float32
        )
        self.gate = nn.Linear(
            latent_dim, intermediate_dim, bias=False, dtype=torch.float32
        )
        self.output = nn.Linear(
            intermediate_dim, latent_dim, bias=False, dtype=torch.float32
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(F.silu(self.gate(x)) * self.value(x))


class FullWidthMoEExpert(nn.Module):
    """Always-on shared expert that remains in the full hidden dimension."""

    def __init__(self, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.value = nn.Linear(
            hidden_dim, intermediate_dim, bias=False, dtype=torch.float32
        )
        self.gate = nn.Linear(
            hidden_dim, intermediate_dim, bias=False, dtype=torch.float32
        )
        self.output = nn.Linear(
            intermediate_dim, hidden_dim, bias=False, dtype=torch.float32
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(F.silu(self.gate(x)) * self.value(x))


class LatentMoEResidual(nn.Module):
    """Latent-MoE residual adapted to the token-pruning head.

    The router reads the full-width token, while routed experts share one
    down-projection and execute in ``hidden_dim / alpha``. Padding tokens are
    excluded from routing and load-balancing statistics.
    """

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        base_experts: int,
        top_k: int,
        alpha: int,
        variant: str,
        shared_experts: int,
        dropout: float,
        residual_scale: float,
        aux_loss_coef: float,
        z_loss_coef: float,
    ):
        super().__init__()
        if alpha < 1 or hidden_dim % alpha != 0:
            raise ValueError(
                f"latent_moe_alpha={alpha} must divide hidden size {hidden_dim}"
            )
        if variant not in {"eff", "acc"}:
            raise ValueError("latent_moe_variant must be 'eff' or 'acc'")
        if base_experts < 1 or top_k < 1:
            raise ValueError("Latent-MoE expert counts and top-k must be positive")
        if intermediate_dim < 1 or shared_experts < 0:
            raise ValueError("Invalid Latent-MoE intermediate/shared expert count")

        self.hidden_dim = hidden_dim
        self.latent_dim = hidden_dim // alpha
        self.num_experts = base_experts * alpha
        self.top_k = top_k * alpha if variant == "acc" else top_k
        if self.top_k > self.num_experts:
            raise ValueError(
                f"Effective top-k {self.top_k} exceeds {self.num_experts} experts"
            )
        self.variant = variant
        self.aux_loss_coef = aux_loss_coef
        self.z_loss_coef = z_loss_coef

        self.norm = nn.RMSNorm(hidden_dim)
        self.down = nn.Linear(
            hidden_dim, self.latent_dim, bias=False, dtype=torch.float32
        )
        self.up = nn.Linear(
            self.latent_dim, hidden_dim, bias=False, dtype=torch.float32
        )
        self.router = nn.Linear(
            hidden_dim, self.num_experts, bias=False, dtype=torch.float32
        )
        self.experts = nn.ModuleList(
            LatentMoEExpert(self.latent_dim, intermediate_dim)
            for _ in range(self.num_experts)
        )
        self.shared_experts = nn.ModuleList(
            FullWidthMoEExpert(hidden_dim, intermediate_dim)
            for _ in range(shared_experts)
        )
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(
            torch.tensor(float(residual_scale), dtype=torch.float32)
        )
        self.aux_loss = torch.tensor(0.0)
        self.z_loss = torch.tensor(0.0)

    def forward(
        self,
        x: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        original_shape = x.shape
        flat = x.reshape(-1, self.hidden_dim)
        if token_mask is None:
            valid = torch.ones(flat.size(0), dtype=torch.bool, device=x.device)
        else:
            valid = token_mask.reshape(-1).bool()
        valid_indices = valid.nonzero(as_tuple=False).squeeze(-1)
        if valid_indices.numel() == 0:
            zero = x.sum() * 0.0
            self.aux_loss = zero
            self.z_loss = zero
            return x

        tokens = self.norm(flat.index_select(0, valid_indices).float())
        router_logits = self.router(tokens)
        router_probs = F.softmax(router_logits, dim=-1)
        route_weights, route_indices = router_probs.topk(self.top_k, dim=-1)
        route_weights = route_weights / route_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-9)

        route_frequency = torch.zeros_like(router_probs)
        route_frequency.scatter_(1, route_indices, 1.0)
        route_frequency = route_frequency.sum(dim=0)
        route_frequency = route_frequency / route_frequency.sum().clamp_min(1.0)
        mean_probability = router_probs.mean(dim=0)
        self.aux_loss = self.aux_loss_coef * self.num_experts * torch.sum(
            route_frequency * mean_probability
        )
        self.z_loss = self.z_loss_coef * torch.logsumexp(
            router_logits, dim=-1
        ).square().mean()

        latent_tokens = self.down(tokens).float()
        latent_output = torch.zeros_like(latent_tokens)
        for expert_index, expert in enumerate(self.experts):
            selected = (route_indices == expert_index).nonzero(as_tuple=False)
            if selected.numel() == 0:
                continue
            token_indices = selected[:, 0]
            route_slots = selected[:, 1]
            expert_output = expert(latent_tokens.index_select(0, token_indices))
            expert_weights = route_weights[token_indices, route_slots].unsqueeze(-1)
            latent_output.index_add_(
                0,
                token_indices,
                expert_output * expert_weights,
            )

        moe_output = self.up(latent_output)
        for expert in self.shared_experts:
            moe_output = moe_output + expert(tokens)

        # Evaluation wraps full-attention models in FP16 autocast. Keep this
        # trainable head and its residual accumulation in FP32 in both modes.
        updated = flat.float().clone()
        updated.index_add_(
            0,
            valid_indices,
            (self.residual_scale * self.dropout(moe_output)).float(),
        )
        return updated.reshape(original_shape)


class ResidualGatedAdapter(nn.Module):
    """Projected skip plus a small, gated residual branch."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        activation: str,
        alpha_init: float,
    ):
        super().__init__()
        self.activation = activation
        self.skip = nn.Linear(input_dim, output_dim, dtype=torch.float32)
        self.norm = nn.RMSNorm(input_dim)
        self.up = nn.Linear(input_dim, hidden_dim * 2, dtype=torch.float32)
        self.down = nn.Linear(hidden_dim, output_dim, dtype=torch.float32)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.up(self.norm(x))
        if self.activation != "silu":
            projected = projected.float()
        value, gate = projected.chunk(2, dim=-1)
        residual = value * apply_gated_activation(gate, self.activation)
        return self.skip(x) + self.alpha * self.down(residual)


class TwoStageGatedAdapter(nn.Module):
    """Gated bottleneck followed by an output projection."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        activation: str,
    ):
        super().__init__()
        self.activation = activation
        self.up = nn.Linear(input_dim, hidden_dim * 2, dtype=torch.float32)
        self.down = nn.Linear(hidden_dim, output_dim, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.up(x)
        if self.activation != "silu":
            projected = projected.float()
        value, gate = projected.chunk(2, dim=-1)
        return self.down(value * apply_gated_activation(gate, self.activation))


class LoRALinear(nn.Module):
    """Minimal mixed-precision LoRA wrapper for a frozen backbone linear layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.scale = float(alpha) / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(
            base_layer.in_features, rank, bias=False, dtype=torch.float32
        )
        self.lora_b = nn.Linear(
            rank, base_layer.out_features, bias=False, dtype=torch.float32
        )
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_layer(x)
        update = self.lora_b(self.lora_a(self.dropout(x.float()))) * self.scale
        return base + update.to(base.dtype)


def add_lora_to_backbone(
    backbone: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
) -> List[str]:
    """Replace Qwen attention and MLP projections with trainable LoRA wrappers."""

    targets = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    replacements = []
    for name, module in list(backbone.named_modules()):
        if not isinstance(module, nn.Linear) or name.rsplit(".", 1)[-1] not in targets:
            continue
        parent_name, child_name = name.rsplit(".", 1)
        parent = backbone.get_submodule(parent_name)
        setattr(parent, child_name, LoRALinear(module, rank, alpha, dropout))
        replacements.append(name)
    if not replacements:
        raise ValueError("No Qwen attention/MLP linear layers were found for LoRA")
    return replacements


class BidirectionalLinearAttention(nn.Module):
    """Non-causal kernel attention with linear sequence-length memory."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim, dtype=torch.float32)
        self.k_proj = nn.Linear(embed_dim, embed_dim, dtype=torch.float32)
        self.v_proj = nn.Linear(embed_dim, embed_dim, dtype=torch.float32)
        self.out_proj = nn.Linear(embed_dim, embed_dim, dtype=torch.float32)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, None]:
        if need_weights:
            raise ValueError("Linear attention does not materialize an LxL weight matrix")
        # Evaluation uses autocast for the legacy full-attention path. Force
        # the kernel reductions back to FP32; FP16 K^T V accumulation can
        # overflow even when the final normalized output is well-scaled.
        q = F.elu(self._split_heads(self.q_proj(query)).float()) + 1.0
        k = F.elu(self._split_heads(self.k_proj(key)).float()) + 1.0
        v = self._split_heads(self.v_proj(value)).float()
        if key_padding_mask is not None:
            valid = (~key_padding_mask).to(k.dtype)[:, None, :, None]
            k = k * valid
            v = v * valid
        kv = torch.einsum("bhld,bhle->bhde", k, v)
        k_sum = k.sum(dim=2)
        numerator = torch.einsum("bhld,bhde->bhle", q, kv)
        denominator = torch.einsum("bhld,bhd->bhl", q, k_sum).clamp_min(1e-6)
        output = numerator / denominator.unsqueeze(-1)
        output = output.transpose(1, 2).contiguous().view(
            query.size(0), query.size(1), self.embed_dim
        )
        return self.out_proj(output), None


class ResidualReLU2Adapter(nn.Module):
    """Dual-path adapter with a normalized squared-ReLU residual branch."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.skip = nn.Linear(input_dim, output_dim, dtype=torch.float32)
        self.norm = nn.LayerNorm(input_dim)
        self.up = nn.Linear(input_dim, hidden_dim, dtype=torch.float32)
        self.down = nn.Linear(hidden_dim, output_dim, dtype=torch.float32)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.up(self.norm(x))
        residual = F.relu(residual).square()
        residual = self.down(residual)
        return self.skip(x) + self.alpha * residual


class SquaredReLUFeedForward(nn.Module):
    """Position-wise ReLU-squared FFN used in native-width context blocks."""

    def __init__(self, model_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.up = nn.Linear(model_dim, hidden_dim, dtype=torch.float32)
        self.down = nn.Linear(hidden_dim, model_dim, dtype=torch.float32)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.up(x)).square()
        return self.down(self.dropout(x))


class TokenScorer(nn.Module):
    """
    双头模型：body + 打分头 & 压缩头
    - 压缩头：token-level MLP，输出 [B, L] logits，用于压缩损失
    - 打分头：LLM使用共享的input embedding权重作为lm_head
    - 多层特征融合：拼接前层、中层、后层的hidden states增强语义表达
    """

    def __init__(
        self,
        model_name: str,
        tokenizer: AutoTokenizer = None,
        bottleneck: int = 256,
        dropout: float = 0.1,
        num_finetune_layers: int = 0,
        num_fusion_layers: int = 1,
        num_heads: int = 8,
        use_multi_layer_fusion: bool = False,
        last_layer_expansion_size: int = 0,
        last_layer_adapter_type: str = "swiglu",
        last_layer_activation: str = "silu",
        last_layer_adapter_hidden_size: int = 0,
        last_layer_adapter_alpha: float = 0.1,
        backbone_stop_layer: int = 0,
        attention_type: str = "full",
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        latent_moe_position: str = "none",
        latent_moe_variant: str = "eff",
        latent_moe_alpha: int = 4,
        latent_moe_base_experts: int = 4,
        latent_moe_top_k: int = 2,
        latent_moe_intermediate_size: int = 256,
        latent_moe_shared_experts: int = 0,
        latent_moe_residual_scale: float = 0.1,
        latent_moe_aux_loss_coef: float = 0.01,
        latent_moe_z_loss_coef: float = 0.001,
        early_layer_ratio: float = 0.25,
        middle_layer_ratio: float = 0.5,
        compression_head_type: str = "ffn",
    ):
        super().__init__()
        self.is_llm = True  # LLM-only (BERT path removed)
        self.use_multi_layer_fusion = use_multi_layer_fusion
        self.last_layer_expansion_size = last_layer_expansion_size
        self.last_layer_adapter_type = last_layer_adapter_type
        self.last_layer_activation = last_layer_activation
        self.last_layer_adapter_hidden_size = last_layer_adapter_hidden_size
        self.last_layer_adapter_alpha = last_layer_adapter_alpha
        self.backbone_stop_layer = backbone_stop_layer
        self.attention_type = attention_type
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.latent_moe_position = latent_moe_position

        if backbone_stop_layer < 0:
            raise ValueError("backbone_stop_layer must be non-negative")
        if backbone_stop_layer > 0 and use_multi_layer_fusion:
            raise ValueError(
                "backbone_stop_layer is only supported with multi-layer "
                "fusion disabled"
            )
        if attention_type not in {"full", "linear"}:
            raise ValueError(f"Unknown attention_type: {attention_type}")
        if lora_rank < 0:
            raise ValueError("lora_rank must be non-negative")
        if lora_rank > 0 and num_finetune_layers > 0:
            raise ValueError("LoRA and full-layer finetuning are mutually exclusive")
        if latent_moe_position not in {
            "none",
            "pre_expansion",
            "pre_attention",
            "post_attention",
        }:
            raise ValueError(
                "latent_moe_position must be none, pre_expansion, "
                "pre_attention, or post_attention"
            )
        if use_multi_layer_fusion and latent_moe_position == "pre_expansion":
            raise ValueError(
                "pre_expansion Latent-MoE requires multi-layer fusion disabled"
            )

        # 1. 统一使用AutoModel加载backbone
        # Directly optimizing FP16 decoder weights produces non-finite
        # gradients on this backbone. Preserve the exact FP16 frozen baseline,
        # while using BF16's wider exponent range for full-layer finetuning.
        self.backbone_dtype = (
            torch.bfloat16 if num_finetune_layers > 0 else torch.float16
        )
        self.backbone = AutoModel.from_pretrained(
            model_name,
            dtype=self.backbone_dtype,
            attn_implementation="flash_attention_2",
            device_map=None,
        )

        if backbone_stop_layer > 0:
            layer_owner = None
            if hasattr(self.backbone, "layers"):
                layer_owner = self.backbone
            elif hasattr(self.backbone, "model") and hasattr(
                self.backbone.model, "layers"
            ):
                layer_owner = self.backbone.model

            if layer_owner is None:
                raise ValueError(
                    f"Cannot locate transformer layers on "
                    f"{type(self.backbone).__name__}"
                )

            original_layers = layer_owner.layers
            original_layer_count = len(original_layers)
            if backbone_stop_layer > original_layer_count:
                raise ValueError(
                    f"Requested backbone stop layer {backbone_stop_layer}, "
                    f"but the backbone has only {original_layer_count} layers"
                )

            layer_owner.layers = nn.ModuleList(
                list(original_layers[:backbone_stop_layer])
            )
            self.backbone.config.num_hidden_layers = backbone_stop_layer
            if is_main_process(0):
                console.print(
                    "Backbone early exit enabled: executing decoder layers "
                    f"1-{backbone_stop_layer} of {original_layer_count}"
                )
        hidden_size = self.backbone.config.hidden_size

        # 2. 计算多层特征融合的层索引
        self.last_layer_expansion = nn.Identity()
        if self.use_multi_layer_fusion:
            if last_layer_expansion_size > 0:
                raise ValueError(
                    "last_layer_expansion_size is only valid when "
                    "multi-layer fusion is disabled"
                )
            num_layers = self.backbone.config.num_hidden_layers
            self.early_layer_idx = max(1, int(num_layers * early_layer_ratio))
            self.middle_layer_idx = max(1, int(num_layers * middle_layer_ratio))
            self.final_layer_idx = num_layers  # 最后一层

            # 融合后的特征维度是3倍
            self.fused_hidden_size = hidden_size * 3

            if is_main_process(0):
                console.print(
                    f"Multi-layer fusion enabled: layers {self.early_layer_idx}, "
                    f"{self.middle_layer_idx}, {self.final_layer_idx} (total {num_layers} layers)"
                )
                console.print(f"Fused feature dimension: {self.fused_hidden_size}")
        else:
            if last_layer_adapter_type == "relu2_blocks":
                if last_layer_expansion_size > 0:
                    raise ValueError(
                        "relu2_blocks operates at the native hidden size; "
                        "last_layer_expansion_size must be 0"
                    )
                if last_layer_adapter_hidden_size <= 0:
                    raise ValueError(
                        "last_layer_adapter_hidden_size must be positive "
                        "for relu2_blocks"
                    )
            if last_layer_expansion_size > 0:
                if last_layer_expansion_size % num_heads != 0:
                    raise ValueError(
                        "last_layer_expansion_size must be divisible by num_heads"
                    )
                self.fused_hidden_size = last_layer_expansion_size
                if last_layer_adapter_type == "swiglu":
                    self.last_layer_expansion = SwiGLUExpansion(
                        hidden_size, last_layer_expansion_size
                    )
                elif last_layer_adapter_type == "gated":
                    self.last_layer_expansion = GatedExpansion(
                        hidden_size,
                        last_layer_expansion_size,
                        activation=last_layer_activation,
                    )
                elif last_layer_adapter_type == "rmsnorm_gated":
                    self.last_layer_expansion = GatedExpansion(
                        hidden_size,
                        last_layer_expansion_size,
                        activation=last_layer_activation,
                        pre_norm=True,
                    )
                elif last_layer_adapter_type == "residual_gated":
                    if last_layer_adapter_hidden_size <= 0:
                        raise ValueError(
                            "last_layer_adapter_hidden_size must be positive "
                            "for residual_gated"
                        )
                    self.last_layer_expansion = ResidualGatedAdapter(
                        hidden_size,
                        last_layer_adapter_hidden_size,
                        last_layer_expansion_size,
                        last_layer_activation,
                        last_layer_adapter_alpha,
                    )
                elif last_layer_adapter_type == "two_stage_gated":
                    if last_layer_adapter_hidden_size <= 0:
                        raise ValueError(
                            "last_layer_adapter_hidden_size must be positive "
                            "for two_stage_gated"
                        )
                    self.last_layer_expansion = TwoStageGatedAdapter(
                        hidden_size,
                        last_layer_adapter_hidden_size,
                        last_layer_expansion_size,
                        last_layer_activation,
                    )
                elif last_layer_adapter_type == "relu2_residual":
                    if last_layer_adapter_hidden_size <= 0:
                        raise ValueError(
                            "last_layer_adapter_hidden_size must be positive "
                            "for relu2_residual"
                        )
                    self.last_layer_expansion = ResidualReLU2Adapter(
                        input_dim=hidden_size,
                        hidden_dim=last_layer_adapter_hidden_size,
                        output_dim=last_layer_expansion_size,
                        alpha_init=last_layer_adapter_alpha,
                    )
                else:
                    raise ValueError(
                        "Unknown last_layer_adapter_type: "
                        f"{last_layer_adapter_type}"
                    )
                if is_main_process(0):
                    console.print(
                        f"Last-layer {last_layer_adapter_type} adapter enabled: "
                        f"{hidden_size} -> {last_layer_expansion_size}"
                    )
            else:
                self.fused_hidden_size = hidden_size

        self.latent_moe = None
        if latent_moe_position != "none":
            latent_moe_width = (
                hidden_size
                if latent_moe_position == "pre_expansion"
                else self.fused_hidden_size
            )
            self.latent_moe = LatentMoEResidual(
                hidden_dim=latent_moe_width,
                intermediate_dim=latent_moe_intermediate_size,
                base_experts=latent_moe_base_experts,
                top_k=latent_moe_top_k,
                alpha=latent_moe_alpha,
                variant=latent_moe_variant,
                shared_experts=latent_moe_shared_experts,
                dropout=dropout,
                residual_scale=latent_moe_residual_scale,
                aux_loss_coef=latent_moe_aux_loss_coef,
                z_loss_coef=latent_moe_z_loss_coef,
            )
            if is_main_process(0):
                console.print(
                    f"Latent-MoE enabled at {latent_moe_position}: "
                    f"d={latent_moe_width}, latent={self.latent_moe.latent_dim}, "
                    f"experts={self.latent_moe.num_experts}, "
                    f"top-k={self.latent_moe.top_k}, "
                    f"variant={latent_moe_variant}"
                )

        # 3. Word embedding as lm_head for yes/no scoring
        self.word_embeddings = self.backbone.get_input_embeddings().weight
        if tokenizer:
            self.token_yes_id = tokenizer.convert_tokens_to_ids("yes")
            self.token_no_id = tokenizer.convert_tokens_to_ids("no")

        # 4. 冻结/解冻backbone参数的逻辑保持不变
        for p in self.backbone.parameters():
            p.requires_grad = False

        if lora_rank > 0:
            lora_modules = add_lora_to_backbone(
                self.backbone,
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )
            if is_main_process(0):
                console.print(
                    f"LoRA enabled on {len(lora_modules)} attention/MLP projections: "
                    f"rank={lora_rank}, alpha={lora_alpha}"
                )

        if num_finetune_layers > 0:
            layers = None
            # Qwen3Model exposes decoder blocks directly as ``layers``. Keep
            # compatibility with GPT-style and wrapped causal-LM backbones.
            if hasattr(self.backbone, "layers"):
                layers = self.backbone.layers
            elif hasattr(self.backbone, "model") and hasattr(
                self.backbone.model, "layers"
            ):
                layers = self.backbone.model.layers
            elif hasattr(self.backbone, "transformer") and hasattr(
                self.backbone.transformer, "h"
            ):
                layers = self.backbone.transformer.h

            if layers is None:
                raise ValueError(
                    f"Cannot locate transformer layers on {type(self.backbone).__name__}"
                )
            if num_finetune_layers > len(layers):
                raise ValueError(
                    f"Requested {num_finetune_layers} finetune layers, "
                    f"but backbone only has {len(layers)}"
                )
            for layer in layers[-num_finetune_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True

        self.backbone.eval()

        # 5. 压缩头和融合层 - 使用融合后的特征维度
        self.dropout = nn.Dropout(dropout)
        self.num_fusion_layers = num_fusion_layers
        self.num_heads = num_heads
        attention_class = (
            nn.MultiheadAttention
            if attention_type == "full"
            else BidirectionalLinearAttention
        )
        self.fusion_layers = nn.ModuleList()
        for _ in range(num_fusion_layers):
            if attention_type == "full":
                attention_layer = attention_class(
                    embed_dim=self.fused_hidden_size,
                    num_heads=num_heads,
                    batch_first=True,
                )
            else:
                attention_layer = attention_class(
                    embed_dim=self.fused_hidden_size,
                    num_heads=num_heads,
                )
            self.fusion_layers.append(attention_layer)
        self.fusion_norms = nn.ModuleList(
            [nn.LayerNorm(self.fused_hidden_size) for _ in range(num_fusion_layers)]
        )
        self.use_relu2_context_blocks = last_layer_adapter_type == "relu2_blocks"
        if self.use_relu2_context_blocks:
            self.fusion_ffn_norms = nn.ModuleList(
                [nn.LayerNorm(self.fused_hidden_size) for _ in range(num_fusion_layers)]
            )
            self.fusion_ffns = nn.ModuleList(
                [
                    SquaredReLUFeedForward(
                        self.fused_hidden_size,
                        last_layer_adapter_hidden_size,
                        dropout,
                    )
                    for _ in range(num_fusion_layers)
                ]
            )
            if is_main_process(0):
                console.print(
                    "Native ReLU2 context head enabled: "
                    f"{num_fusion_layers} blocks, width={self.fused_hidden_size}, "
                    f"ffn_hidden={last_layer_adapter_hidden_size}"
                )
        else:
            self.fusion_ffn_norms = nn.ModuleList()
            self.fusion_ffns = nn.ModuleList()

        # 【改进】使用现代化的压缩头架构
        self.compression_head_type = compression_head_type
        if compression_head_type == "ffn":
            # Transformer-style FFN: LayerNorm -> expand -> GELU -> project
            expansion_dim = bottleneck * 2
            self.compression_head = nn.Sequential(
                nn.LayerNorm(self.fused_hidden_size),
                nn.Linear(self.fused_hidden_size, expansion_dim, dtype=torch.float32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(expansion_dim, bottleneck, dtype=torch.float32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(bottleneck, 1, dtype=torch.float32),
            )
        elif compression_head_type == "simple":
            # 保留原始简单结构（向后兼容）
            self.compression_head = nn.Sequential(
                nn.Linear(self.fused_hidden_size, bottleneck, dtype=torch.float32),
                nn.Tanh(),
                nn.Linear(bottleneck, 1, dtype=torch.float32),
            )
        elif compression_head_type == "residual":
            # 带残差连接的深层MLP
            self.compression_head = ResidualMLP(
                self.fused_hidden_size, bottleneck, dropout
            )
        elif compression_head_type == "crf":
            # CRF序列建模压缩头
            self.compression_head = CRFCompressionHead(
                self.fused_hidden_size, bottleneck, dropout
            )
        else:
            raise ValueError(f"Unknown compression_head_type: {compression_head_type}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        # 前向获取hidden states
        backbone_outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            # Intermediate activations are only needed by multi-layer fusion.
            # In last-layer-only mode, avoid retaining every decoder layer.
            output_hidden_states=self.use_multi_layer_fusion,
            return_dict=True,
        )

        # 【多层特征融合】提取前、中、后三层的hidden states并拼接
        if self.use_multi_layer_fusion:
            # hidden_states是一个tuple: (embedding_output, layer_1, ..., layer_n)
            # 索引0是embedding，索引1-n是各transformer层的输出
            all_hidden_states = backbone_outputs.hidden_states

            early_hidden = all_hidden_states[self.early_layer_idx].float()  # [B, L, H]
            middle_hidden = all_hidden_states[
                self.middle_layer_idx
            ].float()  # [B, L, H]
            final_hidden = all_hidden_states[self.final_layer_idx].float()  # [B, L, H]

            # 拼接三层特征 -> [B, L, 3H]
            fused_hidden = torch.cat(
                [early_hidden, middle_hidden, final_hidden], dim=-1
            )

            h_for_compression = fused_hidden  # 压缩头使用融合特征
        else:
            # Last-layer-only mode consumes the backbone's normalized final
            # representation and does not request intermediate activations.
            raw_last_hidden = backbone_outputs.last_hidden_state.float()  # [B, L, H]
            if self.latent_moe_position == "pre_expansion":
                raw_last_hidden = self.latent_moe(
                    raw_last_hidden,
                    attention_mask,
                )
            h_for_compression = self.last_layer_expansion(raw_last_hidden)

        # 打分头始终使用经过LayerNorm的last_hidden_state
        last_hidden = backbone_outputs.last_hidden_state.float()  # [B, L, H]
        h_for_scoring = last_hidden

        # --- 压缩头逻辑 ---
        h = h_for_compression
        key_padding_mask = (attention_mask == 0).to(h.device)
        attention_weights_list = []
        if self.latent_moe_position == "pre_attention":
            h = self.latent_moe(h, attention_mask)

        for layer_idx, (attn_layer, norm_layer) in enumerate(
            zip(self.fusion_layers, self.fusion_norms)
        ):
            if self.use_relu2_context_blocks:
                attn_input = norm_layer(h)
                attn_output, attn_weights = attn_layer(
                    attn_input,
                    attn_input,
                    attn_input,
                    key_padding_mask=key_padding_mask,
                    need_weights=return_attention,
                )
            else:
                attn_output, attn_weights = attn_layer(
                    h,
                    h,
                    h,
                    key_padding_mask=key_padding_mask,
                    need_weights=return_attention,
                )
            if return_attention:
                attention_weights_list.append(attn_weights)
            if self.use_relu2_context_blocks:
                h = h + self.dropout(attn_output)
                ffn_input = self.fusion_ffn_norms[layer_idx](h)
                h = h + self.dropout(self.fusion_ffns[layer_idx](ffn_input))
            else:
                h = norm_layer(attn_output + h)
        if self.latent_moe_position == "post_attention":
            h = self.latent_moe(h, attention_mask)
        h_compression = self.dropout(h)

        # 根据压缩头类型处理输出
        if self.compression_head_type == "crf":
            # CRF头返回发射分数 [B, L, 2]，需要特殊处理
            token_emissions = self.compression_head(h_compression)  # [B, L, 2]
            # 为了与其他head保持一致的接口，将class 1的logit作为token_logits
            token_logits = token_emissions[:, :, 1] - token_emissions[:, :, 0]  # [B, L]
        else:
            token_logits = self.compression_head(h_compression).squeeze(-1)  # [B, L]

        # --- Scoring head (LLM: yes/no logprob from last token) ---
        batch_size = h_for_scoring.size(0)
        last_token_indices = attention_mask.sum(dim=1) - 1
        last_token_indices = torch.clamp(last_token_indices, min=0)
        last_hidden_for_scoring = h_for_scoring[
            torch.arange(batch_size, device=h_for_scoring.device), last_token_indices
        ]
        # Only two vocabulary rows are needed. Computing and materializing all
        # 151k vocabulary logits is mathematically unnecessary.
        answer_token_ids = torch.tensor(
            [self.token_no_id, self.token_yes_id],
            dtype=torch.long,
            device=self.word_embeddings.device,
        )
        answer_embeddings = self.word_embeddings.index_select(
            0, answer_token_ids
        ).to(last_hidden_for_scoring.dtype)
        logits_stack = F.linear(last_hidden_for_scoring, answer_embeddings)
        log_probs = F.log_softmax(logits_stack.float(), dim=1)
        score_logits = log_probs[:, 1]

        result = {
            "token_logits": token_logits,
            "score_logits": score_logits,
        }
        if self.compression_head_type == "crf":
            result["token_emissions"] = token_emissions
        if self.latent_moe is not None:
            result["moe_regularization_loss"] = (
                self.latent_moe.aux_loss + self.latent_moe.z_loss
            )

        if return_attention:
            result["attention_weights"] = attention_weights_list
            if self.use_multi_layer_fusion:
                result["early_hidden"] = early_hidden
                result["middle_hidden"] = middle_hidden
                result["final_hidden"] = final_hidden

        return result


class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    用于处理类别不平衡，gamma越大越关注困难样本

    Args:
        alpha: 平衡因子，用于处理类别不平衡 (default: 0.25), alpha代表正样本的权重
        gamma: 聚焦参数，gamma越大越关注困难样本 (default: 2.0)
        reduction: 'mean' or 'sum'
    """

    def __init__(
        self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [N] 原始logits
            targets: [N] 0或1的标签
        """
        # 计算概率
        probs = torch.sigmoid(logits)

        # 计算p_t: 对于正样本用p，负样本用1-p
        p_t = probs * targets + (1 - probs) * (1 - targets)

        # 计算alpha_t: 对于正样本用alpha，负样本用1-alpha
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # Focal Loss = -alpha_t * (1 - p_t)^gamma * log(p_t)
        focal_weight = alpha_t * torch.pow(1 - p_t, self.gamma)
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        focal_loss = focal_weight * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class DictData(BaseModel):
    query: str
    code: str
    kept_frags: List[int]
    score: float

    class Config:
        extra = "allow"


def format_instruction(instruction: str, query: str) -> str:
    """格式化instruction和query部分（LLM风格）"""
    if instruction is None:
        instruction = (
            "Given a web search query, retrieve relevant passages that answer the query"
        )
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "


def kept_frags_to_label(
    kept_frags: List[int],
    code: str,
    tokenizer: AutoTokenizer,
) -> torch.Tensor:
    """
    kept_frags : 1-based line numbers to KEEP (mask=1), others mask=0
    code       : 原始代码字符串
    return     : 1-D torch.FloatTensor, length = len(tokenize(code)), 1.0=keep, 0.0=prune
    """
    # 1. 计算每行的字符区间
    lines = code.splitlines(keepends=True)
    keep_char_spans = []
    char_cnt = 0
    for idx, line in enumerate(lines, 1):
        if idx in kept_frags:
            keep_char_spans.append((char_cnt, char_cnt + len(line)))
        char_cnt += len(line)

    # 2. tokenize code（不加特殊token，因为会在pair encoding时统一处理）
    enc = tokenizer(code, add_special_tokens=False, return_offsets_mapping=True)
    code_tokens = enc["input_ids"]
    offsets = enc["offset_mapping"]  # List[(start, end)]

    # 3. 构造 mask：遍历每个code token，检查其字符区间是否与kept行重叠
    mask = torch.zeros(len(code_tokens), dtype=torch.float32)
    for i, (tok_s, tok_e) in enumerate(offsets):
        # 只要token与任意保留行有交集，就标记为1
        for ks, ke in keep_char_spans:
            if tok_s < ke and tok_e > ks:  # 有交集
                mask[i] = 1.0
                break

    return mask


class CodePruneDataset(Dataset):
    def __init__(
        self,
        data: List[DictData],
        tokenizer: AutoTokenizer,
        max_length: int = 8192,
        instruction: str = None,
        compute_class_ratio: bool = True,
        dynamic_padding: bool = False,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instruction = instruction
        self.dynamic_padding = dynamic_padding

        self.pos_ratio = None
        self.neg_ratio = None
        self.auto_focal_alpha = None

        self.prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = tokenizer.encode(self.suffix, add_special_tokens=False)

        # 计算正负类比例并自动设置focal alpha
        if compute_class_ratio:
            self._compute_class_statistics()

    def _compute_class_statistics(self):
        """
        统计数据集中正负类的比例，并自动计算focal loss的alpha参数。

        Focal Loss中的alpha参数用于平衡正负类：
        - alpha越大，对正类的惩罚越大
        - 通常设置为 1 - pos_ratio，即少数类获得更大的权重

        这里采用的策略是：alpha = 1 - pos_ratio，使得少数类（正类）获得更大的权重
        """
        total_pos_tokens = 0
        total_tokens = 0

        console.print("Computing class statistics from dataset...")

        # 采样计算（如果数据集太大，只采样一部分）
        sample_size = min(len(self.data), 1000)  # 最多采样1000条数据
        sample_indices = list(
            range(0, len(self.data), max(1, len(self.data) // sample_size))
        )[:sample_size]

        for idx in tqdm(
            sample_indices,
            desc="Computing class ratio",
            disable=len(sample_indices) < 100,
        ):
            item = self.data[idx]
            # 计算这条数据的code token级别的label
            code_mask = kept_frags_to_label(
                item.kept_frags,
                code=item.code,
                tokenizer=self.tokenizer,
            )
            total_pos_tokens += code_mask.sum().item()
            total_tokens += code_mask.numel()

        if total_tokens > 0:
            self.pos_ratio = total_pos_tokens / total_tokens
            self.neg_ratio = 1 - self.pos_ratio
            # alpha设置为正类的比例（这样负类会获得1-alpha的权重，负类多时权重小）
            # 或者使用1 - pos_ratio让少数类获得更大权重
            self.auto_focal_alpha = self.pos_ratio  # 少数类（正类）获得更大权重

            console.print(
                f"Class statistics computed from {len(sample_indices)} samples:"
            )
            console.print(
                f"  - Positive token ratio: {self.pos_ratio:.4f} ({self.pos_ratio * 100:.2f}%)"
            )
            console.print(
                f"  - Negative token ratio: {self.neg_ratio:.4f} ({self.neg_ratio * 100:.2f}%)"
            )
            console.print(
                f"  - Recommended focal_alpha (auto): {self.auto_focal_alpha:.4f}"
            )
        else:
            console.print("[yellow]No valid tokens found for class statistics[/yellow]")
            self.pos_ratio = 0.5
            self.neg_ratio = 0.5
            self.auto_focal_alpha = 0.5

    def __len__(self) -> int:
        return len(self.data)

    def compute_input_lengths(self, batch_size: int = 256) -> List[int]:
        """Tokenize in batches once for token-budgeted batch construction."""
        lengths: List[int] = []
        queries: List[str] = []
        codes: List[str] = []

        def flush():
            if not queries:
                return
            query_encodings = self.tokenizer(
                queries,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )
            code_encodings = self.tokenizer(
                codes,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
            )
            overhead = len(self.prefix_tokens) + len(self.suffix_tokens)
            for query_ids, code_ids in zip(
                query_encodings["input_ids"], code_encodings["input_ids"]
            ):
                lengths.append(
                    min(overhead + len(query_ids) + len(code_ids), self.max_length)
                )
            queries.clear()
            codes.clear()

        for item in tqdm(self.data, desc="Profiling token lengths"):
            queries.append(format_instruction(self.instruction, item.query))
            codes.append(item.code)
            if len(queries) >= batch_size:
                flush()
        flush()
        return lengths

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._getitem_llm(self.data[idx])

    def _getitem_llm(self, item: DictData) -> Dict[str, Any]:
        """LLM风格：prefix + format_instruction(query) + code + suffix"""
        # 1. 格式化query部分（包含instruction和query，但不包含code）
        formatted_query = format_instruction(self.instruction, item.query)

        # 2. tokenize格式化后的query和code（都不加特殊token）
        query_enc = self.tokenizer(
            formatted_query,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )
        code_enc = self.tokenizer(
            item.code,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )

        query_ids = query_enc["input_ids"]
        code_ids = code_enc["input_ids"]

        # 3. 计算可用长度：total - prefix - suffix
        available_length = (
            self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        query_len = len(query_ids)
        code_len = len(code_ids)

        # 4. 如果超限，只截断code
        if query_len + code_len > available_length:
            code_ids = code_ids[: available_length - query_len]
            code_len = len(code_ids)

        # 5. 拼接：prefix + query + code + suffix
        input_ids = self.prefix_tokens + query_ids + code_ids + self.suffix_tokens
        real_len = len(input_ids)

        # 6. RIGHT padding. Dynamic mode defers padding to collate_fn so each
        # microbatch only pays for its longest sequence.
        output_length = real_len if self.dynamic_padding else self.max_length
        pad_len = output_length - real_len
        input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_len
        attention_mask = [1] * real_len + [0] * pad_len

        # 7. 【关键修改】doc_mask 的计算也需要相应调整
        # RIGHT padding后，code在序列中的位置：prefix + query + **code** + suffix + [pad...]
        doc_start = len(self.prefix_tokens) + query_len
        doc_end = doc_start + code_len

        doc_mask = torch.zeros(output_length, dtype=torch.bool)
        doc_mask[doc_start:doc_end] = True

        # 8. code_labels 的逻辑保持不变，因为doc_start/doc_end是正确的
        code_mask = kept_frags_to_label(
            item.kept_frags,
            code=item.code,
            tokenizer=self.tokenizer,
        )
        code_mask = code_mask[:code_len]
        token_labels = torch.full((output_length,), -100, dtype=torch.long)
        token_labels[doc_start:doc_end] = code_mask.long()

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "doc_mask": doc_mask,
            "token_labels": token_labels,
            "score": torch.tensor(item.score, dtype=torch.float32),
        }


class EffectiveBatchSampler(Sampler[List[int]]):
    """Build efficient microbatches while mixing lengths per optimizer step."""

    def __init__(
        self,
        lengths: List[int],
        effective_batch_size: int,
        max_tokens_per_microbatch: int,
        max_examples_per_microbatch: int,
        seed: int,
        max_attention_elements_per_microbatch: Optional[int] = None,
        bucket_size_multiplier: int = 8,
        shuffle: bool = True,
        pad_to_multiple_of: int = 8,
    ):
        self.lengths = lengths
        self.effective_batch_size = effective_batch_size
        self.max_tokens_per_microbatch = max_tokens_per_microbatch
        self.max_examples_per_microbatch = max_examples_per_microbatch
        self.seed = seed
        self.max_attention_elements_per_microbatch = (
            max_attention_elements_per_microbatch
        )
        self.bucket_size_multiplier = bucket_size_multiplier
        self.shuffle = shuffle
        self.pad_to_multiple_of = pad_to_multiple_of
        self.epoch = 0
        self._batches: Optional[List[List[int]]] = None

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self._batches = None

    def _build_batches(self) -> List[List[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.shuffle:
            order = torch.randperm(len(self.lengths), generator=generator).tolist()
        else:
            order = list(range(len(self.lengths)))

        # Form length-homogeneous microbatches inside large randomized pools so
        # padding and quadratic attention work remain low.
        pool_size = self.effective_batch_size * self.bucket_size_multiplier
        homogeneous_batches: List[List[int]] = []
        for pool_start in range(0, len(order), pool_size):
            pool = order[pool_start : pool_start + pool_size]
            pool.sort(key=self.lengths.__getitem__, reverse=True)
            cursor = 0
            while cursor < len(pool):
                longest = self.lengths[pool[cursor]]
                padded_length = (
                    math.ceil(longest / self.pad_to_multiple_of)
                    * self.pad_to_multiple_of
                )
                capacity = max(
                    1, self.max_tokens_per_microbatch // padded_length
                )
                if self.max_attention_elements_per_microbatch is not None:
                    attention_capacity = max(
                        1,
                        self.max_attention_elements_per_microbatch
                        // (padded_length * padded_length),
                    )
                    capacity = min(capacity, attention_capacity)
                capacity = min(capacity, self.max_examples_per_microbatch)
                end = min(len(pool), cursor + capacity)
                homogeneous_batches.append(pool[cursor:end])
                cursor = end

        # Shuffle whole homogeneous microbatches before accumulation. Each
        # optimizer update therefore receives a random mixture of lengths, as
        # in the baseline, without giving up padding-efficient GPU work.
        if self.shuffle and len(homogeneous_batches) > 1:
            batch_order = torch.randperm(
                len(homogeneous_batches), generator=generator
            ).tolist()
            homogeneous_batches = [
                homogeneous_batches[index] for index in batch_order
            ]

        # Best-fit whole microbatches into exact optimizer groups. This keeps
        # nearly every homogeneous batch intact while mixing independently
        # shuffled length ranges in each optimizer update.
        complete_groups: List[List[List[int]]] = []
        open_groups: List[Tuple[int, List[List[int]]]] = []
        for homogeneous_batch in homogeneous_batches:
            batch_size = len(homogeneous_batch)
            fitting_groups = [
                index
                for index, (remaining, _) in enumerate(open_groups)
                if remaining >= batch_size
            ]
            if fitting_groups:
                group_index = min(
                    fitting_groups, key=lambda index: open_groups[index][0]
                )
            else:
                open_groups.append((self.effective_batch_size, []))
                group_index = len(open_groups) - 1

            remaining, group_batches = open_groups[group_index]
            group_batches.append(homogeneous_batch)
            remaining -= batch_size
            if remaining == 0:
                complete_groups.append(group_batches)
                open_groups.pop(group_index)
            else:
                open_groups[group_index] = (remaining, group_batches)

        if self.shuffle and len(complete_groups) > 1:
            group_order = torch.randperm(
                len(complete_groups), generator=generator
            ).tolist()
            complete_groups = [complete_groups[index] for index in group_order]

        batches = [
            batch for group_batches in complete_groups for batch in group_batches
        ]

        # Atomic bin packing can leave a few incomplete groups. Consolidate
        # only those leftovers, splitting a microbatch solely when an exact
        # optimizer boundary requires it.
        leftovers = [
            batch
            for _, group_batches in open_groups
            for batch in group_batches
        ]
        examples_in_group = 0
        for homogeneous_batch in leftovers:
            cursor = 0
            while cursor < len(homogeneous_batch):
                remaining = self.effective_batch_size - examples_in_group
                take = min(remaining, len(homogeneous_batch) - cursor)
                batches.append(homogeneous_batch[cursor : cursor + take])
                cursor += take
                examples_in_group += take
                if examples_in_group == self.effective_batch_size:
                    examples_in_group = 0
        return batches

    def __iter__(self):
        self._batches = self._build_batches()
        yield from self._batches

    def __len__(self):
        if self._batches is None:
            self._batches = self._build_batches()
        return len(self._batches)


def compute_combined_loss(
    model: TokenScorer,
    batch: Dict[str, Any],
    lambda_score: float = 0.05,
    device: torch.device = None,
    compression_loss_type: str = "bce",
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    use_sample_level_aggregation: bool = True,
    return_outputs: bool = False,
):
    """
    计算组合损失：压缩损失 * (1 - lambda) + 得分损失 * lambda
      - 压缩损失：支持BCE、Focal Loss或CRF，仅在 doc_mask & attention_mask 的位置计算
      - 得分损失：MSE between predicted scores and ground truth scores

    Args:
        compression_loss_type: 'bce', 'focal', or 'crf'
        focal_alpha: Focal Loss的alpha参数（仅当loss_type='focal'时使用）
        focal_gamma: Focal Loss的gamma参数（仅当loss_type='focal'时使用）
        use_sample_level_aggregation: 是否使用样本层面的损失聚合，避免长样本主导梯度更新
            - True: 先对每个样本内的token loss取平均，再对batch内的样本取平均
            - False: 对所有valid token直接取全局平均（原始行为）

    返回：loss 以及日志
    """
    if device is None:
        device = next(model.parameters()).device
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    doc_mask = batch["doc_mask"].to(device, non_blocking=True).bool()
    token_labels = batch["token_labels"].to(device, non_blocking=True)
    ground_truth_scores = batch["scores"].to(device, non_blocking=True)

    # Match the baseline training numerics: the frozen backbone runs in FP16,
    # while selected hidden states and every trainable head operation run in
    # FP32. Evaluation may wrap this function in FP16 autocast separately.
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    token_logits = outputs["token_logits"]  # [B, L]
    score_logits = outputs["score_logits"]  # [B]

    # 处理DDP包装的模型
    actual_model = model.module if hasattr(model, "module") else model

    # 计算压缩损失
    valid_mask = doc_mask & attention_mask.bool() & (token_labels != -100)
    compress_loss = torch.tensor(0.0, device=device)
    pos_rate = 0.0

    if valid_mask.sum() > 0:
        # 检查是否使用CRF头
        use_crf = actual_model.compression_head_type == "crf"

        if use_crf:
            # Align each contiguous document region to position zero, pad to
            # the existing batch width, then perform one batched CRF call.
            # This is loss-equivalent to the former per-sample loop.
            sequence_lengths = valid_mask.sum(dim=1).long()
            nonempty = sequence_lengths > 0
            selected_mask = valid_mask[nonempty]
            selected_lengths = sequence_lengths[nonempty]
            selected_emissions = outputs["token_emissions"][nonempty].float()
            selected_labels = token_labels[nonempty]

            sequence_width = token_logits.size(1)
            document_starts = selected_mask.long().argmax(dim=1)
            offsets = torch.arange(sequence_width, device=device).unsqueeze(0)
            gather_positions = document_starts.unsqueeze(1) + offsets
            gather_positions = gather_positions.clamp(max=sequence_width - 1)
            crf_mask = offsets < selected_lengths.unsqueeze(1)

            packed_emissions = selected_emissions.gather(
                1, gather_positions.unsqueeze(-1).expand(-1, -1, 2)
            )
            packed_labels = selected_labels.gather(1, gather_positions)
            packed_labels = packed_labels.masked_fill(~crf_mask, 0)
            compress_loss = actual_model.compression_head.crf(
                packed_emissions,
                packed_labels,
                crf_mask,
                reduction="mean",
            )
            valid_labels = token_labels[valid_mask]
            pos_rate = float(valid_labels.float().mean().detach().cpu().item())
        elif use_sample_level_aggregation:
            # 【样本层面聚合】先对每个样本内的token loss取平均，再对batch内的样本取平均
            # 这样避免了长样本因token数量多而主导梯度更新
            batch_size = token_logits.size(0)
            sample_losses = []
            total_pos_tokens = 0
            total_valid_tokens = 0

            for i in range(batch_size):
                sample_valid_mask = valid_mask[i]  # [L]
                if sample_valid_mask.sum() == 0:
                    continue

                sample_logits = token_logits[i][sample_valid_mask]  # [num_valid_tokens]
                sample_labels = token_labels[i][
                    sample_valid_mask
                ].float()  # [num_valid_tokens]

                # 统计正负类信息
                total_pos_tokens += sample_labels.sum().item()
                total_valid_tokens += sample_labels.numel()

                if compression_loss_type == "focal":
                    focal_loss_fn = FocalLoss(
                        alpha=focal_alpha, gamma=focal_gamma, reduction="mean"
                    )
                    sample_loss = focal_loss_fn(sample_logits, sample_labels)
                else:  # bce
                    sample_loss = F.binary_cross_entropy_with_logits(
                        sample_logits, sample_labels, reduction="mean"
                    )
                sample_losses.append(sample_loss)

            if len(sample_losses) > 0:
                # 对batch内的样本取平均
                compress_loss = torch.stack(sample_losses).mean()
                pos_rate = total_pos_tokens / max(total_valid_tokens, 1)
            else:
                compress_loss = torch.tensor(0.0, device=device)
                pos_rate = 0.0
        else:
            # 【全局聚合】原始行为：对所有valid token直接取全局平均
            logits_valid = token_logits[valid_mask]
            labels_valid = token_labels[valid_mask].float()

            if compression_loss_type == "focal":
                focal_loss_fn = FocalLoss(
                    alpha=focal_alpha, gamma=focal_gamma, reduction="mean"
                )
                compress_loss = focal_loss_fn(logits_valid, labels_valid)
            else:  # bce
                compress_loss = F.binary_cross_entropy_with_logits(
                    logits_valid, labels_valid, reduction="mean"
                )

            pos_rate = float(labels_valid.mean().detach().cpu().item())

    # Score loss: score_logits are log probs (yes), convert to probability
    score_probs = torch.exp(score_logits)

    score_loss = F.mse_loss(score_probs, ground_truth_scores)

    # 组合损失
    total_loss = compress_loss * (1.0 - lambda_score) + score_loss * lambda_score
    moe_loss = outputs.get("moe_regularization_loss")
    if moe_loss is None or not model.training:
        moe_loss = torch.zeros((), device=device)
    else:
        total_loss = total_loss + moe_loss

    logs = {
        "total_loss": float(total_loss.detach().cpu().item()),
        "compress_loss": float(compress_loss.detach().cpu().item()),
        "score_loss": float(score_loss.detach().cpu().item()),
        "moe_loss": float(moe_loss.detach().cpu().item()),
        "pos_rate": pos_rate,
    }
    if return_outputs:
        outputs["valid_mask"] = valid_mask
        outputs["token_labels"] = token_labels
        return total_loss, logs, outputs
    return total_loss, logs


def collate_fn(batch, pad_token_id: Optional[int] = None, pad_to_multiple_of: int = 1):
    """Custom collate to stack all tensors"""
    max_length = max(b["input_ids"].numel() for b in batch)
    max_length = math.ceil(max_length / pad_to_multiple_of) * pad_to_multiple_of

    def pad(tensor, value):
        return F.pad(tensor, (0, max_length - tensor.numel()), value=value)

    if pad_token_id is None:
        pad_token_id = 0
    input_ids = torch.stack([pad(b["input_ids"], pad_token_id) for b in batch])
    attention_mask = torch.stack([pad(b["attention_mask"], 0) for b in batch])
    doc_mask = torch.stack([pad(b["doc_mask"], False) for b in batch])
    token_labels = torch.stack([pad(b["token_labels"], -100) for b in batch])
    scores = torch.stack([b["score"] for b in batch])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "doc_mask": doc_mask,
        "token_labels": token_labels,
        "scores": scores,
    }


def evaluate(
    model: TokenScorer,
    dataloader,
    threshold: float = 0.5,
    lambda_score: float = 0.05,
    device: torch.device = None,
    rank: int = 0,
    compression_loss_type: str = "bce",
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> Dict[str, Any]:
    """Evaluate model and return metrics using torchmetrics for DDP compatibility

    Returns:
        Dictionary containing:
        - loss, compress_loss, score_loss: float values
        - accuracy, f1, precision, recall: float values
        - confusion_matrix: 2x2 numpy array [[TN, FP], [FN, TP]]
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    # Initialize torchmetrics on the correct device
    accuracy_metric = torchmetrics.Accuracy(task="binary", threshold=threshold).to(
        device
    )
    f1_metric = torchmetrics.F1Score(task="binary", threshold=threshold).to(device)
    precision_metric = torchmetrics.Precision(task="binary", threshold=threshold).to(
        device
    )
    recall_metric = torchmetrics.Recall(task="binary", threshold=threshold).to(device)
    confusion_matrix_metric = torchmetrics.ConfusionMatrix(
        task="binary", threshold=threshold
    ).to(device)

    total_loss = 0.0
    total_compress_loss = 0.0
    total_score_loss = 0.0
    num_samples = 0
    actual_model = model.module if hasattr(model, "module") else model
    evaluation_dtype = getattr(actual_model, "backbone_dtype", torch.float16)

    with torch.inference_mode():
        for batch in tqdm(dataloader):
            eval_autocast = (
                torch.amp.autocast("cuda", dtype=evaluation_dtype)
                if device.type == "cuda" and actual_model.attention_type == "full"
                else nullcontext()
            )
            with eval_autocast:
                loss, logs, outputs = compute_combined_loss(
                    model,
                    batch,
                    lambda_score=lambda_score,
                    device=device,
                    compression_loss_type=compression_loss_type,
                    focal_alpha=focal_alpha,
                    focal_gamma=focal_gamma,
                    return_outputs=True,
                )

            batch_examples = batch["input_ids"].size(0)
            total_loss += logs["total_loss"] * batch_examples
            total_compress_loss += logs["compress_loss"] * batch_examples
            total_score_loss += logs["score_loss"] * batch_examples
            num_samples += batch_examples

            # Reuse the logits from the loss forward pass.
            token_logits = outputs["token_logits"].float()

            token_labels = outputs["token_labels"]
            valid_mask = outputs["valid_mask"]

            if valid_mask.sum() > 0:
                logits_valid = token_logits[valid_mask]
                labels_valid = token_labels[valid_mask].float()

                # Update metrics with probabilities and labels
                probs = torch.sigmoid(logits_valid)
                accuracy_metric.update(probs, labels_valid.long())
                f1_metric.update(probs, labels_valid.long())
                precision_metric.update(probs, labels_valid.long())
                recall_metric.update(probs, labels_valid.long())
                confusion_matrix_metric.update(probs, labels_valid.long())

    # Calculate metrics (synchronized across processes if DDP)
    avg_loss = total_loss / max(num_samples, 1)
    avg_compress_loss = total_compress_loss / max(num_samples, 1)
    avg_score_loss = total_score_loss / max(num_samples, 1)
    accuracy = accuracy_metric.compute().item()
    f1 = f1_metric.compute().item()
    precision = precision_metric.compute().item()
    recall = recall_metric.compute().item()
    confusion_matrix = confusion_matrix_metric.compute().cpu().numpy()

    # Reset metrics for next evaluation
    accuracy_metric.reset()
    f1_metric.reset()
    precision_metric.reset()
    recall_metric.reset()
    confusion_matrix_metric.reset()

    return {
        "loss": avg_loss,
        "compress_loss": avg_compress_loss,
        "score_loss": avg_score_loss,
        "accuracy": accuracy,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": confusion_matrix.tolist(),  # Convert to list for JSON serialization
    }


def save_eval_with_token_scores(
    model,
    dataset: CodePruneDataset,
    val_indices: List[int],
    tokenizer: AutoTokenizer,
    out_path: str,
    device: torch.device,
    rank: int = 0,
    max_dataset_size: int = 100,
):
    """Save eval set with per-code-token scores to a JSONL file.

    Each line contains the original data fields plus `token_scores`:
    list of [token_str, score] for every token in the code (in sequence order).
    Only executed by the main process (caller should guard by rank==0).
    """
    # Only main process writes
    if rank != 0:
        return

    model.eval()
    actual_model = model.module if hasattr(model, "module") else model
    evaluation_dtype = getattr(actual_model, "backbone_dtype", torch.float16)
    out_path = str(out_path)
    small_vis_dataset = val_indices[:max_dataset_size]
    with open(out_path, "w", encoding="utf-8") as fo:
        for idx in tqdm(small_vis_dataset, desc="Saving eval token scores"):
            # HINT: no batch for simplicity
            # original data
            item: DictData = dataset.data[idx]

            # build the same input as dataset would
            sample = dataset[idx]

            input_ids = sample["input_ids"].unsqueeze(0).to(device)
            attention_mask = sample["attention_mask"].unsqueeze(0).to(device)
            doc_mask = sample["doc_mask"]  # on CPU

            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=evaluation_dtype):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)

                token_logits = outputs["token_logits"].float()  # [1, L]
                score_logits = outputs["score_logits"].float()  # [1]

            # token_logits: [1, L] -> squeeze
            logits = token_logits.squeeze(0).cpu()
            probs = torch.sigmoid(logits)

            score_prob = score_logits.squeeze(0).cpu()
            predicted_score = float(torch.exp(score_prob).item())

            # extract code token positions from doc_mask
            code_positions = doc_mask.bool().nonzero(as_tuple=True)[0].tolist()

            code_token_ids = [
                int(sample["input_ids"][pos].item()) for pos in code_positions
            ]
            # convert ids to tokens (batch)
            tokens = tokenizer.convert_ids_to_tokens(code_token_ids)

            token_scores = []
            for tkn, pos in zip(tokens, code_positions):
                score = float(probs[pos].item())
                token_scores.append([tkn, score])

            out_obj = {
                "query": item.query,
                "code": item.code,
                "kept_frags": item.kept_frags,
                "score": item.score,
                "predicted_score": predicted_score,
                "token_scores": token_scores,
            }
            fo.write(json.dumps(out_obj, ensure_ascii=False) + "\n")

    console.print(f"Saved eval token scores to {out_path}")


def export_attention_data(
    model,
    dataset: CodePruneDataset,
    indices: List[int],
    tokenizer: AutoTokenizer,
    out_path: str,
    device: torch.device,
    rank: int = 0,
    max_dataset_size: int = 100,
):
    """Export attention weights and layer features for visualization.

    Each line contains:
    - query, code: original data
    - doc_start, doc_end: code token positions in the sequence
    - attention_weights: list of attention matrices for each fusion layer
    - early_attention, middle_attention, final_attention: average attention per token
      (only if use_multi_layer_fusion is True)
    """
    if rank != 0:
        return

    model.eval()
    actual_model = model.module if hasattr(model, "module") else model
    evaluation_dtype = getattr(actual_model, "backbone_dtype", torch.float16)
    out_path = str(out_path)
    small_dataset = indices[:max_dataset_size]

    with open(out_path, "w", encoding="utf-8") as fo:
        for idx in tqdm(small_dataset, desc="Exporting attention data"):
            item: DictData = dataset.data[idx]
            sample = dataset[idx]

            input_ids = sample["input_ids"].unsqueeze(0).to(device)
            attention_mask = sample["attention_mask"].unsqueeze(0).to(device)
            doc_mask = sample["doc_mask"]

            # Get doc_start and doc_end
            doc_positions = doc_mask.bool().nonzero(as_tuple=True)[0].tolist()
            if not doc_positions:
                continue
            doc_start = doc_positions[0]
            doc_end = doc_positions[-1] + 1

            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=evaluation_dtype):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        return_attention=True,
                    )

            # Extract attention weights
            attention_weights_list = outputs.get("attention_weights", [])

            # Convert attention weights to lists (average over heads if multi-head)
            attention_data = []
            for attn_weights in attention_weights_list:
                if attn_weights.dim() == 4:  # [B, num_heads, L, L]
                    attn_weights = attn_weights.mean(dim=1)  # Average over heads
                # [B, L, L] -> [L, L] -> extract code part
                attn = attn_weights[0].cpu().numpy()  # [L, L]
                code_attn = attn[
                    doc_start:doc_end, doc_start:doc_end
                ]  # [doc_len, doc_len]
                # Average attention: for each code token, average over all positions it attends to
                avg_attn = code_attn.mean(axis=1).tolist()  # [doc_len]
                attention_data.append(avg_attn)

            # If multi-layer fusion, compute separate attention for each layer
            early_attention = None
            middle_attention = None
            final_attention = None

            if actual_model.use_multi_layer_fusion and len(attention_weights_list) > 0:
                # Use the first fusion layer's attention as approximation
                # In practice, we compute attention on the fused features
                # For visualization, we can use the fusion attention as proxy
                if attention_weights_list:
                    fusion_attn = attention_weights_list[0]
                    if fusion_attn.dim() == 4:
                        fusion_attn = fusion_attn.mean(dim=1)
                    fusion_attn = fusion_attn[0].cpu().numpy()
                    code_fusion_attn = fusion_attn[doc_start:doc_end, doc_start:doc_end]
                    avg_fusion = code_fusion_attn.mean(axis=1).tolist()
                    # Use same attention for all layers (since fusion combines them)
                    early_attention = avg_fusion
                    middle_attention = avg_fusion
                    final_attention = avg_fusion

            # Get token offsets for visualization
            code_token_ids = input_ids[0][doc_start:doc_end].cpu().tolist()
            enc = tokenizer(
                item.code, add_special_tokens=False, return_offsets_mapping=True
            )
            offsets = enc["offset_mapping"][: len(code_token_ids)]

            out_obj = {
                "query": item.query,
                "code": item.code,
                "doc_start": int(doc_start),
                "doc_end": int(doc_end),
                "token_offsets": [[int(start), int(end)] for start, end in offsets],
                "attention_weights": attention_data,  # List of [doc_len] arrays
            }

            if early_attention is not None:
                out_obj["early_attention"] = early_attention
                out_obj["middle_attention"] = middle_attention
                out_obj["final_attention"] = final_attention

            fo.write(json.dumps(out_obj, ensure_ascii=False) + "\n")

    console.print(f"Saved attention data to {out_path}")


def train_epoch(
    model: TokenScorer,
    dataloader,
    optimizer,
    scheduler,
    epoch: int,
    writer: SummaryWriter,
    global_step: int,
    lambda_score: float = 0.05,
    rank: int = 0,
    compression_loss_type: str = "bce",
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    use_sample_level_aggregation: bool = True,
    target_effective_batch_size: int = 1,
    examples_per_epoch: Optional[int] = None,
    start_micro_step: int = 0,
    checkpoint_callback=None,
    wandb_run=None,
    max_grad_norm: float = 0.0,
) -> Tuple[int, int]:
    """Train for one epoch"""
    model.train()
    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)

    # Only show progress bar on main process
    if is_main_process(rank):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    else:
        pbar = dataloader

    total_micro_steps = len(dataloader)
    if examples_per_epoch is None:
        examples_per_epoch = len(dataloader.dataset)
    processed_examples = 0
    accumulated_examples = 0
    group_target = min(target_effective_batch_size, examples_per_epoch)
    group_log_sums = {
        "total_loss": 0.0,
        "compress_loss": 0.0,
        "score_loss": 0.0,
        "moe_loss": 0.0,
        "pos_rate": 0.0,
    }

    for micro_step, batch in enumerate(pbar):
        batch_examples = batch["input_ids"].size(0)
        if micro_step < start_micro_step:
            processed_examples += batch_examples
            continue

        if accumulated_examples == 0:
            group_target = min(
                target_effective_batch_size,
                examples_per_epoch - processed_examples,
            )
            for key in group_log_sums:
                group_log_sums[key] = 0.0
        accumulated_examples += batch_examples
        processed_examples += batch_examples
        should_step = (
            accumulated_examples >= group_target
            or micro_step + 1 == total_micro_steps
        )

        sync_context = (
            nullcontext()
            if should_step or not hasattr(model, "no_sync")
            else model.no_sync()
        )
        with sync_context:
            batch_loss, logs = compute_combined_loss(
                model,
                batch,
                lambda_score=lambda_score,
                device=device,
                compression_loss_type=compression_loss_type,
                focal_alpha=focal_alpha,
                focal_gamma=focal_gamma,
                use_sample_level_aggregation=use_sample_level_aggregation,
            )
            (batch_loss * (batch_examples / group_target)).backward()

        for key in group_log_sums:
            group_log_sums[key] += logs[key] * batch_examples

        if not should_step:
            continue

        step_logs = {
            key: value / accumulated_examples
            for key, value in group_log_sums.items()
        }
        if max_grad_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                max_grad_norm,
                error_if_nonfinite=True,
            )
            if is_main_process(rank):
                writer.add_scalar("train/grad_norm", grad_norm, global_step + 1)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        accumulated_examples = 0
        logs = step_logs

        # Log to tensorboard (only on main process)
        if is_main_process(rank):
            current_lrs = scheduler.get_last_lr()
            backbone_learning_rate = current_lrs[0]
            head_learning_rate = current_lrs[-1]
            writer.add_scalar("train/loss_step", logs["total_loss"], global_step)
            writer.add_scalar(
                "train/compress_loss_step", logs["compress_loss"], global_step
            )
            writer.add_scalar("train/score_loss_step", logs["score_loss"], global_step)
            writer.add_scalar("train/moe_loss_step", logs["moe_loss"], global_step)
            writer.add_scalar("train/lr", head_learning_rate, global_step)
            writer.add_scalar(
                "train/backbone_lr", backbone_learning_rate, global_step
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": logs["total_loss"],
                        "train/compress_loss": logs["compress_loss"],
                        "train/score_loss": logs["score_loss"],
                        "train/moe_loss": logs["moe_loss"],
                        "train/positive_rate": logs["pos_rate"],
                        "train/learning_rate": head_learning_rate,
                        "train/backbone_learning_rate": backbone_learning_rate,
                        "train/epoch": epoch,
                    },
                    step=global_step,
                )

            # Update progress bar
            if isinstance(pbar, tqdm):
                pbar.set_postfix(
                    {
                        "loss": f"{logs['total_loss']:.4f}",
                        "c_loss": f"{logs['compress_loss']:.4f}",
                        "s_loss": f"{logs['score_loss']:.4f}",
                        "moe": f"{logs['moe_loss']:.4f}",
                        "lr": f"{head_learning_rate:.2e}",
                    }
                )

        if checkpoint_callback is not None:
            checkpoint_callback(global_step, micro_step + 1)

    return global_step, total_micro_steps


def save_training_checkpoint(
    path: str,
    model: TokenScorer,
    optimizer,
    scheduler,
    epoch: int,
    next_micro_step: int,
    global_step: int,
    best_f1: float,
):
    """Save enough state to resume at the next microbatch."""
    model_without_ddp = model.module if hasattr(model, "module") else model
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "model": model_without_ddp.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "next_micro_step": next_micro_step,
        "global_step": global_step,
        "best_f1": best_f1,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }
    temporary_path = f"{path}.tmp"
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def load_training_checkpoint(path: str, model, optimizer, scheduler, device):
    """Restore model, optimizer, scheduler, and progress state."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model_without_ddp = model.module if hasattr(model, "module") else model
    model_without_ddp.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state_all") is not None:
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["cuda_rng_state_all"]]
        )
    return checkpoint


def load_model_from_checkpoint(
    checkpoint_path: str,
    model_name: str,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> TokenScorer:
    """Load a TokenScorer model from checkpoint path.

    Args:
        checkpoint_path: Path to the model checkpoint directory or .pt file
        model_name: Base model name
        tokenizer: Tokenizer instance
        device: Device to load model on

    Returns:
        Loaded TokenScorer model
    """
    import os

    # Determine config and weights paths
    if os.path.isdir(checkpoint_path):
        config_path = os.path.join(checkpoint_path, "model_config.json")
        weights_path = os.path.join(checkpoint_path, "best_model.pt")
    else:
        # Assume checkpoint_path is the weights file
        weights_path = checkpoint_path
        config_dir = os.path.dirname(checkpoint_path)
        config_path = os.path.join(config_dir, "model_config.json")

    # Load config
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        console.print(f"Loaded config from {config_path}")
    else:
        # Use default config if not found
        console.print(f"[yellow]Config file not found at {config_path}, using default config[/yellow]")
        config = {
            "bottleneck": 256,
            "dropout": 0.1,
            "num_finetune_layers": 2,
            "num_fusion_layers": 1,
            "num_heads": 8,
            "use_multi_layer_fusion": False,
            "last_layer_expansion_size": 0,
            "last_layer_adapter_type": "swiglu",
            "last_layer_activation": "silu",
            "last_layer_adapter_hidden_size": 0,
            "last_layer_adapter_alpha": 0.1,
            "backbone_stop_layer": 0,
            "attention_type": "full",
            "lora_rank": 0,
            "lora_alpha": 16.0,
            "lora_dropout": 0.05,
            "latent_moe_position": "none",
            "latent_moe_variant": "eff",
            "latent_moe_alpha": 4,
            "latent_moe_base_experts": 4,
            "latent_moe_top_k": 2,
            "latent_moe_intermediate_size": 256,
            "latent_moe_shared_experts": 0,
            "latent_moe_residual_scale": 0.1,
            "latent_moe_aux_loss_coef": 0.01,
            "latent_moe_z_loss_coef": 0.001,
            "early_layer_ratio": 0.25,
            "middle_layer_ratio": 0.5,
            "compression_head_type": "simple",
        }

    # Create model
    model = TokenScorer(
        model_name=model_name,
        tokenizer=tokenizer,
        bottleneck=config.get("bottleneck", 256),
        dropout=config.get("dropout", 0.1),
        num_finetune_layers=config.get("num_finetune_layers", 0),
        num_fusion_layers=config.get("num_fusion_layers", 1),
        num_heads=config.get("num_heads", 8),
        use_multi_layer_fusion=config.get("use_multi_layer_fusion", False),
        last_layer_expansion_size=config.get("last_layer_expansion_size", 0),
        last_layer_adapter_type=config.get("last_layer_adapter_type", "swiglu"),
        last_layer_activation=config.get("last_layer_activation", "silu"),
        last_layer_adapter_hidden_size=config.get(
            "last_layer_adapter_hidden_size", 0
        ),
        last_layer_adapter_alpha=config.get("last_layer_adapter_alpha", 0.1),
        backbone_stop_layer=config.get("backbone_stop_layer", 0),
        attention_type=config.get("attention_type", "full"),
        lora_rank=config.get("lora_rank", 0),
        lora_alpha=config.get("lora_alpha", 16.0),
        lora_dropout=config.get("lora_dropout", 0.05),
        latent_moe_position=config.get("latent_moe_position", "none"),
        latent_moe_variant=config.get("latent_moe_variant", "eff"),
        latent_moe_alpha=config.get("latent_moe_alpha", 4),
        latent_moe_base_experts=config.get("latent_moe_base_experts", 4),
        latent_moe_top_k=config.get("latent_moe_top_k", 2),
        latent_moe_intermediate_size=config.get(
            "latent_moe_intermediate_size", 256
        ),
        latent_moe_shared_experts=config.get("latent_moe_shared_experts", 0),
        latent_moe_residual_scale=config.get("latent_moe_residual_scale", 0.1),
        latent_moe_aux_loss_coef=config.get("latent_moe_aux_loss_coef", 0.01),
        latent_moe_z_loss_coef=config.get("latent_moe_z_loss_coef", 0.001),
        early_layer_ratio=config.get("early_layer_ratio", 0.25),
        middle_layer_ratio=config.get("middle_layer_ratio", 0.5),
        compression_head_type=config.get("compression_head_type", "ffn"),
    )

    # Load weights
    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        console.print(f"Loaded weights from {weights_path}")
    else:
        raise FileNotFoundError(f"Weights file not found at {weights_path}")

    model = model.to(device)
    model.eval()
    return model


def evaluate_multiple_models(
    model_paths: List[str],
    eval_dataloader,
    model_name: str,
    tokenizer: AutoTokenizer,
    threshold: float,
    device: torch.device,
    rank: int,
) -> List[Dict[str, Any]]:
    """Evaluate multiple models and return their metrics.

    Each model's configuration (lambda_score, compression_loss_type, etc.)
    is loaded from its own model_config.json file.

    Args:
        model_paths: List of paths to model checkpoints
        eval_dataloader: DataLoader for evaluation
        model_name: Base model name
        tokenizer: Tokenizer instance
        threshold: Classification threshold
        device: Device to run evaluation on
        rank: Process rank

    Returns:
        List of dictionaries containing model path and metrics
    """
    results = []

    for model_path in model_paths:
        if is_main_process(rank):
            console.print(f"\n[bold]{'=' * 60}[/bold]")
            console.print(f"Evaluating model: {model_path}")
            console.print(f"[bold]{'=' * 60}[/bold]")

        try:
            # Load model
            model = load_model_from_checkpoint(
                checkpoint_path=model_path,
                model_name=model_name,
                tokenizer=tokenizer,
                device=device,
            )

            # Load model-specific config for evaluation parameters
            if os.path.isdir(model_path):
                config_path = os.path.join(model_path, "model_config.json")
            else:
                config_dir = os.path.dirname(model_path)
                config_path = os.path.join(config_dir, "model_config.json")

            # Read config to get model-specific eval parameters
            if os.path.exists(config_path):
                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                lambda_score = config.get("lambda_score", 0.05)
                compression_loss_type = config.get("compression_loss_type", "bce")
                focal_alpha = config.get("focal_alpha", 0.25)
                focal_gamma = config.get("focal_gamma", 2.0)

                if is_main_process(rank):
                    console.print(
                        f"Using model config: lambda_score={lambda_score}, "
                        f"compression_loss_type={compression_loss_type}, "
                        f"focal_alpha={focal_alpha}, focal_gamma={focal_gamma}"
                    )
            else:
                console.print(
                    f"[yellow]Config not found at {config_path}, using default eval parameters[/yellow]"
                )
                lambda_score = 0.05
                compression_loss_type = "bce"
                focal_alpha = 0.25
                focal_gamma = 2.0

            # Evaluate
            metrics = evaluate(
                model=model,
                dataloader=eval_dataloader,
                threshold=threshold,
                lambda_score=lambda_score,
                device=device,
                rank=rank,
                compression_loss_type=compression_loss_type,
                focal_alpha=focal_alpha,
                focal_gamma=focal_gamma,
            )

            # Add model path to results
            result = {"model_path": model_path, **metrics}
            results.append(result)

            if is_main_process(rank):
                console.print(
                    f"Results - Loss: {metrics['loss']:.4f}, "
                    f"C_Loss: {metrics['compress_loss']:.4f}, "
                    f"S_Loss: {metrics['score_loss']:.4f}, "
                    f"Acc: {metrics['accuracy']:.4f}, "
                    f"Prec: {metrics['precision']:.4f}, "
                    f"Rec: {metrics['recall']:.4f}, "
                    f"F1: {metrics['f1']:.4f}"
                )

            # Clean up
            del model
            torch.cuda.empty_cache()

        except Exception as e:
            console.print(f"[red]Failed to evaluate model {model_path}: {str(e)}[/red]")
            import traceback

            traceback.print_exc()

    return results


def print_comparison_summary(results: List[Dict[str, Any]]):
    """Print a formatted comparison table of evaluation results.

    Args:
        results: List of dictionaries containing model paths and metrics
    """
    if not results:
        console.print("[yellow]No results to display[/yellow]")
        return

    console.print("\n" + "=" * 140)
    console.print("MODEL COMPARISON SUMMARY")
    console.print("=" * 140)

    headers = [
        "Model Path",
        "Loss",
        "C_Loss",
        "S_Loss",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
    ]
    col_widths = [40, 10, 10, 10, 10, 10, 10, 10]

    header_row = ""
    for header, width in zip(headers, col_widths):
        header_row += f"{header:<{width}}"
    console.print(header_row)
    console.print("-" * 140)

    for result in results:
        mname = os.path.basename(result["model_path"])
        if len(mname) > 38:
            mname = "..." + mname[-35:]

        row = f"{mname:<40}"
        row += f"{result['loss']:<10.4f}"
        row += f"{result['compress_loss']:<10.4f}"
        row += f"{result['score_loss']:<10.4f}"
        row += f"{result['accuracy']:<10.4f}"
        row += f"{result['precision']:<10.4f}"
        row += f"{result['recall']:<10.4f}"
        row += f"{result['f1']:<10.4f}"
        console.print(row)

    console.print("=" * 140)

    # Find and highlight best models
    best_f1_idx = max(range(len(results)), key=lambda i: results[i]["f1"])
    best_acc_idx = max(range(len(results)), key=lambda i: results[i]["accuracy"])
    best_precision_idx = max(range(len(results)), key=lambda i: results[i]["precision"])
    best_recall_idx = max(range(len(results)), key=lambda i: results[i]["recall"])

    console.print(
        f"\nBest F1: {results[best_f1_idx]['f1']:.4f} - {os.path.basename(results[best_f1_idx]['model_path'])}"
    )
    console.print(
        f"Best Accuracy: {results[best_acc_idx]['accuracy']:.4f} - {os.path.basename(results[best_acc_idx]['model_path'])}"
    )
    console.print(
        f"Best Precision: {results[best_precision_idx]['precision']:.4f} - {os.path.basename(results[best_precision_idx]['model_path'])}"
    )
    console.print(
        f"Best Recall: {results[best_recall_idx]['recall']:.4f} - {os.path.basename(results[best_recall_idx]['model_path'])}"
    )

    console.print("\n" + "=" * 140)
    console.print("CONFUSION MATRICES")
    console.print("=" * 140)
    for result in results:
        mname = os.path.basename(result["model_path"])
        cm = result["confusion_matrix"]
        console.print(f"\n{mname}:")
        console.print(f"  [[TN={cm[0][0]:.0f}, FP={cm[0][1]:.0f}],")
        console.print(f"   [FN={cm[1][0]:.0f}, TP={cm[1][1]:.0f}]]")

        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        total = tn + fp + fn + tp
        if total > 0:
            console.print(f"  Total predictions: {total:.0f}")
            console.print(f"  Positive rate: {(tp + fp) / total * 100:.2f}%")
            console.print(f"  Negative rate: {(tn + fn) / total * 100:.2f}%")

    console.print("=" * 140 + "\n")


train_app = typer.Typer(help="Train LLM token scorer for code pruning")


@train_app.command()
def main(
    input_file: str = typer.Option(..., "-i", "--input-file", help="Path to input data file (JSONL)"),
    model_name: str = typer.Option(..., "--model-name", help="Base model name or path (e.g. Qwen/Qwen3-Reranker-0.6B)"),
    hidden_size: int = typer.Option(256, "--hidden-size"),
    dropout: float = typer.Option(0.1, "--dropout"),
    batch_size: int = typer.Option(4, "--batch-size"),
    gradient_accumulation_steps: int = typer.Option(
        1, "--gradient-accumulation-steps", min=1
    ),
    effective_batch_size: Optional[int] = typer.Option(
        None, "--effective-batch-size", min=1
    ),
    dynamic_padding: bool = typer.Option(False, "--dynamic-padding"),
    max_tokens_per_microbatch: Optional[int] = typer.Option(
        None, "--max-tokens-per-microbatch", min=1
    ),
    max_attention_elements_per_microbatch: Optional[int] = typer.Option(
        None, "--max-attention-elements-per-microbatch", min=1
    ),
    length_bucket_multiplier: int = typer.Option(
        8, "--length-bucket-multiplier", min=1
    ),
    epochs: int = typer.Option(2, "--epochs"),
    scheduler_epochs: Optional[int] = typer.Option(
        None,
        "--scheduler-epochs",
        min=1,
        help=(
            "Cosine-schedule horizon in epochs. Defaults to --epochs; set this "
            "when stopping early while reproducing a longer planned run."
        ),
    ),
    lr: float = typer.Option(1e-4, "--lr"),
    backbone_lr: Optional[float] = typer.Option(None, "--backbone-lr"),
    max_grad_norm: float = typer.Option(0.0, "--max-grad-norm", min=0.0),
    warmup_ratio: float = typer.Option(
        0.1,
        "--warmup-ratio",
        min=0.0,
        max=1.0,
        help="Warmup fraction of the first epoch (not of total training steps)",
    ),
    threshold: float = typer.Option(0.5, "--threshold"),
    train_split: float = typer.Option(0.9, "--train-split"),
    max_length: int = typer.Option(8192, "--max-length", min=128),
    max_samples: Optional[int] = typer.Option(None, "--max-samples", min=1),
    log_dir: str = typer.Option("llm_experiments/token_scorer", "--log-dir"),
    checkpoint_steps: int = typer.Option(50, "--checkpoint-steps", min=0),
    metrics_only: bool = typer.Option(False, "--metrics-only"),
    resume_from: Optional[str] = typer.Option(None, "--resume-from"),
    wandb_project: Optional[str] = typer.Option(None, "--wandb-project"),
    wandb_entity: Optional[str] = typer.Option(None, "--wandb-entity"),
    wandb_run_name: Optional[str] = typer.Option(None, "--wandb-run-name"),
    wandb_mode: str = typer.Option("online", "--wandb-mode"),
    seed: int = typer.Option(42, "--seed"),
    instruction: str = typer.Option(
        "Given a query, judge if the document(code) is related to query.",
        "--instruction",
    ),
    num_finetune_layers: int = typer.Option(0, "--num-finetune-layers"),
    weight_decay: float = typer.Option(0.01, "--weight-decay"),
    num_fusion_layers: int = typer.Option(1, "--num-fusion-layers"),
    num_heads: int = typer.Option(8, "--num-heads"),
    last_layer_expansion_size: int = typer.Option(
        0, "--last-layer-expansion-size", min=0
    ),
    last_layer_adapter_type: str = typer.Option(
        "swiglu", "--last-layer-adapter-type"
    ),
    last_layer_activation: str = typer.Option(
        "silu", "--last-layer-activation"
    ),
    last_layer_adapter_hidden_size: int = typer.Option(
        0, "--last-layer-adapter-hidden-size", min=0
    ),
    last_layer_adapter_alpha: float = typer.Option(
        0.1, "--last-layer-adapter-alpha"
    ),
    backbone_stop_layer: int = typer.Option(
        0, "--backbone-stop-layer", min=0
    ),
    attention_type: str = typer.Option("full", "--attention-type"),
    lora_rank: int = typer.Option(0, "--lora-rank", min=0),
    lora_alpha: float = typer.Option(16.0, "--lora-alpha"),
    lora_dropout: float = typer.Option(0.05, "--lora-dropout"),
    latent_moe_position: str = typer.Option("none", "--latent-moe-position"),
    latent_moe_variant: str = typer.Option("eff", "--latent-moe-variant"),
    latent_moe_alpha: int = typer.Option(4, "--latent-moe-alpha", min=1),
    latent_moe_base_experts: int = typer.Option(
        4, "--latent-moe-base-experts", min=1
    ),
    latent_moe_top_k: int = typer.Option(2, "--latent-moe-top-k", min=1),
    latent_moe_intermediate_size: int = typer.Option(
        256, "--latent-moe-intermediate-size", min=1
    ),
    latent_moe_shared_experts: int = typer.Option(
        0, "--latent-moe-shared-experts", min=0
    ),
    latent_moe_residual_scale: float = typer.Option(
        0.1, "--latent-moe-residual-scale"
    ),
    latent_moe_aux_loss_coef: float = typer.Option(
        0.01, "--latent-moe-aux-loss-coef", min=0.0
    ),
    latent_moe_z_loss_coef: float = typer.Option(
        0.001, "--latent-moe-z-loss-coef", min=0.0
    ),
    lambda_score: float = typer.Option(0.05, "--lambda-score"),
    compression_head_type: str = typer.Option("ffn", "--compression-head-type"),
    compression_loss_type: str = typer.Option("focal", "--compression-loss-type"),
    focal_alpha: float = typer.Option(0.25, "--focal-alpha"),
    auto_focal_alpha: bool = typer.Option(False, "--auto-focal-alpha"),
    focal_gamma: float = typer.Option(2.0, "--focal-gamma"),
    use_sample_level_aggregation: bool = typer.Option(True, "--use-sample-level-aggregation"),
    no_sample_level_aggregation: bool = typer.Option(False, "--no-sample-level-aggregation"),
    use_multi_layer_fusion: bool = typer.Option(False, "--use-multi-layer-fusion"),
    early_layer_ratio: float = typer.Option(0.25, "--early-layer-ratio"),
    middle_layer_ratio: float = typer.Option(0.5, "--middle-layer-ratio"),
    eval_only: bool = typer.Option(False, "--eval-only"),
    eval_dataset: Optional[str] = typer.Option(None, "--eval-dataset"),
    model_paths: Optional[List[str]] = typer.Option(None, "--model-paths"),
    export_attention: Optional[str] = typer.Option(None, "--export-attention"),
    attention_dataset: Optional[str] = typer.Option(None, "--attention-dataset"),
    max_attention_samples: int = typer.Option(100, "--max-attention-samples"),
):
    args = type("Args", (), {
        "input_file": input_file,
        "model_name": model_name,
        "hidden_size": hidden_size,
        "dropout": dropout,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "effective_batch_size": effective_batch_size,
        "dynamic_padding": dynamic_padding,
        "max_tokens_per_microbatch": max_tokens_per_microbatch,
        "max_attention_elements_per_microbatch": max_attention_elements_per_microbatch,
        "length_bucket_multiplier": length_bucket_multiplier,
        "epochs": epochs,
        "scheduler_epochs": scheduler_epochs,
        "lr": lr,
        "backbone_lr": backbone_lr,
        "max_grad_norm": max_grad_norm,
        "warmup_ratio": warmup_ratio,
        "threshold": threshold,
        "train_split": train_split,
        "max_length": max_length,
        "max_samples": max_samples,
        "log_dir": log_dir,
        "checkpoint_steps": checkpoint_steps,
        "metrics_only": metrics_only,
        "resume_from": resume_from,
        "wandb_project": wandb_project,
        "wandb_entity": wandb_entity,
        "wandb_run_name": wandb_run_name,
        "wandb_mode": wandb_mode,
        "seed": seed,
        "instruction": instruction,
        "num_finetune_layers": num_finetune_layers,
        "weight_decay": weight_decay,
        "num_fusion_layers": num_fusion_layers,
        "num_heads": num_heads,
        "last_layer_expansion_size": last_layer_expansion_size,
        "last_layer_adapter_type": last_layer_adapter_type,
        "last_layer_activation": last_layer_activation,
        "last_layer_adapter_hidden_size": last_layer_adapter_hidden_size,
        "last_layer_adapter_alpha": last_layer_adapter_alpha,
        "backbone_stop_layer": backbone_stop_layer,
        "attention_type": attention_type,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "latent_moe_position": latent_moe_position,
        "latent_moe_variant": latent_moe_variant,
        "latent_moe_alpha": latent_moe_alpha,
        "latent_moe_base_experts": latent_moe_base_experts,
        "latent_moe_top_k": latent_moe_top_k,
        "latent_moe_intermediate_size": latent_moe_intermediate_size,
        "latent_moe_shared_experts": latent_moe_shared_experts,
        "latent_moe_residual_scale": latent_moe_residual_scale,
        "latent_moe_aux_loss_coef": latent_moe_aux_loss_coef,
        "latent_moe_z_loss_coef": latent_moe_z_loss_coef,
        "lambda_score": lambda_score,
        "compression_head_type": compression_head_type,
        "compression_loss_type": compression_loss_type,
        "focal_alpha": focal_alpha,
        "auto_focal_alpha": auto_focal_alpha,
        "focal_gamma": focal_gamma,
        "use_sample_level_aggregation": use_sample_level_aggregation,
        "no_sample_level_aggregation": no_sample_level_aggregation,
        "use_multi_layer_fusion": use_multi_layer_fusion,
        "early_layer_ratio": early_layer_ratio,
        "middle_layer_ratio": middle_layer_ratio,
        "eval_only": eval_only,
        "eval_dataset": eval_dataset,
        "model_paths": model_paths,
        "export_attention": export_attention,
        "attention_dataset": attention_dataset,
        "max_attention_samples": max_attention_samples,
    })()
    run_started_at = time.time()

    # Setup DDP
    rank, world_size, local_rank = setup_ddp()

    # Set device
    if world_size > 1:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    tokenizer.padding_side = "left"
    if is_main_process(rank):
        console.print(f"World size: {world_size}, Rank: {rank}, Local rank: {local_rank}")

        if args.eval_only:
            if args.model_paths is None or len(args.model_paths) == 0:
                console.print("[red]--eval-only requires --model-paths to be specified[/red]")
                cleanup_ddp()
                exit(1)
            if args.eval_dataset is None:
                console.print("[red]--eval-only requires --eval-dataset to be specified[/red]")
                cleanup_ddp()
                exit(1)
            console.print("Running in EVALUATION-ONLY mode")
            console.print(f"Eval dataset: {args.eval_dataset}")
            console.print(f"Models to evaluate: {len(args.model_paths)}")
        else:
            console.print(f"Loading training data from {args.input_file}")

    # Load data based on mode
    if args.eval_only:
        # Evaluation-only mode: load eval dataset
        eval_data: List[DictData] = []
        with open(args.eval_dataset, "r") as f:
            for i, line in enumerate(f):
                try:
                    eval_data.append(DictData(**json.loads(line)))
                except json.JSONDecodeError:
                    if is_main_process(rank):
                        console.print(f"[yellow]Skipping line {i}: JSON decode error[/yellow]")
                    continue
                except Exception:
                    continue

        if is_main_process(rank):
            console.print(f"Loaded {len(eval_data)} evaluation samples")

        data = eval_data  # Use eval data as main data
    else:
        # Training mode: load training data
        data: List[DictData] = []
        with open(args.input_file, "r") as f:
            for i, line in enumerate(f):
                try:
                    data.append(DictData(**json.loads(line)))
                except json.JSONDecodeError:
                    if is_main_process(rank):
                        console.print(f"[yellow]Skipping line {i}: JSON decode error[/yellow]")
                    continue
                except Exception:
                    continue

        if is_main_process(rank):
            console.print(f"Loaded {len(data)} samples")

    if args.max_samples is not None:
        data = data[: args.max_samples]
        if is_main_process(rank):
            console.print(f"Limited dataset to {len(data)} samples")

    # 确定是否计算类别统计（仅在非eval-only模式下且需要自动alpha时计算）
    compute_class_ratio = not args.eval_only and args.auto_focal_alpha

    dataset = CodePruneDataset(
        data,
        tokenizer,
        max_length=args.max_length,
        instruction=args.instruction,
        compute_class_ratio=compute_class_ratio,
        dynamic_padding=args.dynamic_padding,
    )

    # 处理自动focal alpha
    use_sample_level_aggregation = (
        args.use_sample_level_aggregation and not args.no_sample_level_aggregation
    )

    if args.auto_focal_alpha and dataset.auto_focal_alpha is not None:
        effective_focal_alpha = dataset.auto_focal_alpha
        if is_main_process(rank):
            console.print(f"Using auto-computed focal_alpha: {effective_focal_alpha:.4f}")
    else:
        effective_focal_alpha = args.focal_alpha
        if is_main_process(rank) and not args.eval_only:
            console.print(f"Using manual focal_alpha: {effective_focal_alpha:.4f}")

    if is_main_process(rank):
        console.print(f"Sample-level loss aggregation: {use_sample_level_aggregation}")

    # Handle attention export mode (before creating dataset)
    if args.export_attention:
        if args.model_paths is None or len(args.model_paths) == 0:
            console.print("[red]--export-attention requires --model-paths to be specified[/red]")
            cleanup_ddp()
            exit(1)

        # Load dataset for attention export
        attention_dataset_path = (
            args.attention_dataset or args.eval_dataset or args.input_file
        )
        if not attention_dataset_path:
            console.print(
                "[red]--export-attention requires --attention-dataset or --eval-dataset or --input-file[/red]"
            )
            cleanup_ddp()
            exit(1)

        attention_data: List[DictData] = []
        with open(attention_dataset_path, "r") as f:
            for i, line in enumerate(f):
                try:
                    attention_data.append(DictData(**json.loads(line)))
                except json.JSONDecodeError:
                    if is_main_process(rank):
                        console.print(f"[yellow]Skipping line {i}: JSON decode error[/yellow]")
                    continue
                except Exception:
                    continue

        if is_main_process(rank):
            console.print(f"Loaded {len(attention_data)} samples for attention export")

        # Create dataset
        attention_dataset = CodePruneDataset(
            attention_data,
            tokenizer,
            max_length=args.max_length,
            instruction=args.instruction,
            compute_class_ratio=False,
            dynamic_padding=args.dynamic_padding,
        )

        # Export attention for each model
        for model_path in args.model_paths:
            if is_main_process(rank):
                console.print(f"\n[bold]{'=' * 60}[/bold]")
                console.print(f"Exporting attention for model: {model_path}")
                console.print(f"[bold]{'=' * 60}[/bold]")

            # Load model
            model = load_model_from_checkpoint(
                checkpoint_path=model_path,
                model_name=model_name,
                tokenizer=tokenizer,
                device=device,
            )

            if world_size > 1:
                model = DDP(model, device_ids=[local_rank], output_device=local_rank)

            # Export attention data
            output_path = args.export_attention
            if len(args.model_paths) > 1:
                # Add model name to output path if multiple models
                model_name_suffix = (
                    os.path.basename(model_path).replace(".pt", "").replace("/", "_")
                )
                base_path = os.path.splitext(output_path)[0]
                ext = os.path.splitext(output_path)[1]
                output_path = f"{base_path}_{model_name_suffix}{ext}"

            export_attention_data(
                model=model,
                dataset=attention_dataset,
                indices=list(range(len(attention_dataset))),
                tokenizer=tokenizer,
                out_path=output_path,
                device=device,
                rank=rank,
                max_dataset_size=args.max_attention_samples,
            )

            del model
            torch.cuda.empty_cache()

        cleanup_ddp()
        exit(0)

    # Handle eval-only mode
    if args.eval_only:
        # In eval-only mode, use the entire dataset for evaluation
        if is_main_process(rank):
            console.print(f"Eval dataset size: {len(dataset)}")

        # Create sampler for DDP
        if world_size > 1:
            eval_sampler = DistributedSampler(
                dataset, num_replicas=world_size, rank=rank, shuffle=False
            )
        else:
            eval_sampler = None

        # Create eval dataloader
        eval_batch_size = args.batch_size
        dynamic_collate = partial(
            collate_fn,
            pad_token_id=tokenizer.pad_token_id,
            pad_to_multiple_of=8,
        )
        eval_loader = DataLoader(
            dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            sampler=eval_sampler,
            collate_fn=dynamic_collate,
            pin_memory=True,
            num_workers=2,
            persistent_workers=True,
        )

        # Evaluate all models
        if is_main_process(rank):
            console.print("\n" + "=" * 60)
            console.print("Starting multi-model evaluation")
            console.print("=" * 60 + "\n")

        results = evaluate_multiple_models(
            model_paths=args.model_paths,
            eval_dataloader=eval_loader,
            model_name=model_name,
            tokenizer=tokenizer,
            threshold=args.threshold,
            device=device,
            rank=rank,
        )

        # Print comparison summary
        if is_main_process(rank):
            print_comparison_summary(results)

            # Save results to JSON file
            results_path = f"{args.log_dir}/multi_model_comparison.json"
            os.makedirs(args.log_dir, exist_ok=True)
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            console.print(f"Saved comparison results to {results_path}")

        # Cleanup and exit
        cleanup_ddp()
        exit(0)

    # Training mode: Split train/val
    train_size = int(len(dataset) * args.train_split)
    val_size = len(dataset) - train_size
    split_generator = torch.Generator().manual_seed(args.seed)
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size], generator=split_generator
    )

    if is_main_process(rank):
        console.print(f"Train size: {train_size}, Val size: {val_size}")

    effective_batch_size = args.effective_batch_size or (
        args.batch_size * args.gradient_accumulation_steps * world_size
    )
    dynamic_collate = partial(
        collate_fn,
        pad_token_id=tokenizer.pad_token_id,
        pad_to_multiple_of=8,
    )

    # Create samplers for DDP
    if world_size > 1:
        if args.max_tokens_per_microbatch is not None:
            raise ValueError(
                "--max-tokens-per-microbatch currently supports single-GPU training"
            )
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.seed,
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=world_size, rank=rank, shuffle=False
        )
        shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle = True

    loader_generator = torch.Generator().manual_seed(args.seed)
    effective_batch_sampler = None
    if args.max_tokens_per_microbatch is not None:
        if not args.dynamic_padding:
            raise ValueError(
                "--max-tokens-per-microbatch requires --dynamic-padding"
            )
        input_lengths = dataset.compute_input_lengths()
        train_lengths = [input_lengths[index] for index in train_dataset.indices]
        val_lengths = [input_lengths[index] for index in val_dataset.indices]
        effective_batch_sampler = EffectiveBatchSampler(
            train_lengths,
            effective_batch_size=effective_batch_size,
            max_tokens_per_microbatch=args.max_tokens_per_microbatch,
            max_examples_per_microbatch=args.batch_size,
            seed=args.seed,
            max_attention_elements_per_microbatch=(
                args.max_attention_elements_per_microbatch
            ),
            bucket_size_multiplier=args.length_bucket_multiplier,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=effective_batch_sampler,
            collate_fn=dynamic_collate,
            pin_memory=True,
            num_workers=2,
            persistent_workers=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            sampler=train_sampler,
            collate_fn=dynamic_collate,
            pin_memory=True,
            num_workers=2,
            persistent_workers=True,
            generator=loader_generator,
        )

    if args.max_tokens_per_microbatch is not None:
        val_batch_sampler = EffectiveBatchSampler(
            val_lengths,
            effective_batch_size=args.batch_size,
            max_tokens_per_microbatch=args.max_tokens_per_microbatch,
            max_examples_per_microbatch=args.batch_size,
            seed=args.seed,
            max_attention_elements_per_microbatch=(
                args.max_attention_elements_per_microbatch
            ),
            bucket_size_multiplier=args.length_bucket_multiplier,
            shuffle=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_sampler=val_batch_sampler,
            collate_fn=dynamic_collate,
            pin_memory=True,
            num_workers=2,
            persistent_workers=True,
        )
    else:
        # Evaluation has no activation gradients and can safely use the
        # training microbatch cap.
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            collate_fn=dynamic_collate,
            pin_memory=True,
            num_workers=2,
            persistent_workers=True,
        )

    if is_main_process(rank):
        console.print(f"Initializing model: {model_name}")
        console.print(
            f"Finetuning last {args.num_finetune_layers} layers, Weight decay: {args.weight_decay}"
        )

    scorer = TokenScorer(
        model_name=model_name,
        tokenizer=tokenizer,
        bottleneck=args.hidden_size,
        dropout=args.dropout,
        num_finetune_layers=args.num_finetune_layers,
        num_fusion_layers=args.num_fusion_layers,
        num_heads=args.num_heads,
        use_multi_layer_fusion=args.use_multi_layer_fusion,
        last_layer_expansion_size=args.last_layer_expansion_size,
        last_layer_adapter_type=args.last_layer_adapter_type,
        last_layer_activation=args.last_layer_activation,
        last_layer_adapter_hidden_size=args.last_layer_adapter_hidden_size,
        last_layer_adapter_alpha=args.last_layer_adapter_alpha,
        backbone_stop_layer=args.backbone_stop_layer,
        attention_type=args.attention_type,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        latent_moe_position=args.latent_moe_position,
        latent_moe_variant=args.latent_moe_variant,
        latent_moe_alpha=args.latent_moe_alpha,
        latent_moe_base_experts=args.latent_moe_base_experts,
        latent_moe_top_k=args.latent_moe_top_k,
        latent_moe_intermediate_size=args.latent_moe_intermediate_size,
        latent_moe_shared_experts=args.latent_moe_shared_experts,
        latent_moe_residual_scale=args.latent_moe_residual_scale,
        latent_moe_aux_loss_coef=args.latent_moe_aux_loss_coef,
        latent_moe_z_loss_coef=args.latent_moe_z_loss_coef,
        early_layer_ratio=args.early_layer_ratio,
        middle_layer_ratio=args.middle_layer_ratio,
        compression_head_type=args.compression_head_type,  # 新增
    )
    scorer = scorer.to(device)

    # Wrap model with DDP
    if world_size > 1:
        scorer = DDP(
            scorer,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
        model_without_ddp = scorer.module
    else:
        model_without_ddp = scorer

    # Count trainable parameters
    total_params = sum(p.numel() for p in scorer.parameters())
    trainable_params = sum(p.numel() for p in scorer.parameters() if p.requires_grad)

    if is_main_process(rank):
        console.print(
            f"Total parameters: {total_params:,}, Trainable: {trainable_params:,}"
        )
        trainable_backbone_names = [
            name
            for name, parameter in model_without_ddp.backbone.named_parameters()
            if parameter.requires_grad
        ]
        console.print(
            f"Trainable backbone tensors: {len(trainable_backbone_names)}"
        )
        for name in trainable_backbone_names:
            console.print(f"  backbone.{name}")

    # Separate parameters into backbone and head
    backbone_params = list(model_without_ddp.backbone.parameters())
    backbone_param_ids = set(id(p) for p in backbone_params)
    head_params = [
        p for p in model_without_ddp.parameters() if id(p) not in backbone_param_ids
    ]

    # Filter for trainable parameters only
    backbone_params_trainable = [p for p in backbone_params if p.requires_grad]
    head_params_trainable = [p for p in head_params if p.requires_grad]

    # Create parameter groups with different weight decay
    param_groups = [
        {
            "params": backbone_params_trainable,
            "lr": args.backbone_lr if args.backbone_lr is not None else args.lr,
            "weight_decay": args.weight_decay,  # Apply weight decay to backbone
        },
        {
            "params": head_params_trainable,
            "lr": args.lr,
            "weight_decay": 0.0,  # HINT: No weight decay for classification head
        },
    ]

    optimizer = torch.optim.AdamW(param_groups)  # HINT: change to Muon optimizer

    # Calculate total training steps
    optimizer_steps_per_epoch = math.ceil(
        len(train_dataset) / effective_batch_size
    )
    scheduler_epochs = (
        args.scheduler_epochs
        if args.scheduler_epochs is not None
        else args.epochs
    )
    if scheduler_epochs < args.epochs:
        raise ValueError("--scheduler-epochs must be at least --epochs")
    num_training_steps = optimizer_steps_per_epoch * scheduler_epochs
    # Keep warmup duration stable when changing the epoch count. A ratio of
    # 0.1 means the first 10% of epoch 1, not 10% of the complete run.
    num_warmup_steps = int(optimizer_steps_per_epoch * args.warmup_ratio)

    # Create cosine scheduler with linear warmup
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    if is_main_process(rank):
        console.print(f"Total training steps: {num_training_steps}")
        if scheduler_epochs != args.epochs:
            console.print(
                f"Training epochs: {args.epochs}; cosine schedule horizon: "
                f"{scheduler_epochs} epochs"
            )
        console.print(
            f"Microbatches per epoch: {len(train_loader)}, "
            f"effective batch: {effective_batch_size}, "
            f"max tokens per microbatch: {args.max_tokens_per_microbatch}, "
            "max attention elements per microbatch: "
            f"{args.max_attention_elements_per_microbatch}"
        )
        console.print(
            f"Warmup steps: {num_warmup_steps} "
            f"({args.warmup_ratio * 100:.1f}% of epoch 1)"
        )

    writer = SummaryWriter(args.log_dir) if is_main_process(rank) else None
    wandb_run = None
    if is_main_process(rank) and args.wandb_project:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            mode=args.wandb_mode,
            dir=args.log_dir,
            config={
                "model_name": args.model_name,
                "dataset": args.input_file,
                "dataset_size": len(dataset),
                "train_size": len(train_dataset),
                "validation_size": len(val_dataset),
                "epochs": args.epochs,
                "learning_rate": args.lr,
                "backbone_learning_rate": args.backbone_lr,
                "max_grad_norm": args.max_grad_norm,
                "effective_batch_size": effective_batch_size,
                "microbatch_cap": args.batch_size,
                "max_tokens_per_microbatch": args.max_tokens_per_microbatch,
                "max_attention_elements_per_microbatch": (
                    args.max_attention_elements_per_microbatch
                ),
                "length_bucket_multiplier": args.length_bucket_multiplier,
                "max_length": args.max_length,
                "dynamic_padding": args.dynamic_padding,
                "training_precision": (
                    "bf16_backbone_fp32_head"
                    if args.num_finetune_layers > 0
                    else "fp16_backbone_fp32_head"
                ),
                "compression_head_type": args.compression_head_type,
                "last_layer_expansion_size": args.last_layer_expansion_size,
                "last_layer_adapter_type": args.last_layer_adapter_type,
                "last_layer_activation": args.last_layer_activation,
                "last_layer_adapter_hidden_size": (
                    args.last_layer_adapter_hidden_size
                ),
                "last_layer_adapter_alpha": args.last_layer_adapter_alpha,
                "backbone_stop_layer": args.backbone_stop_layer,
                "attention_type": args.attention_type,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
                "latent_moe_position": args.latent_moe_position,
                "latent_moe_variant": args.latent_moe_variant,
                "latent_moe_alpha": args.latent_moe_alpha,
                "latent_moe_base_experts": args.latent_moe_base_experts,
                "latent_moe_top_k": args.latent_moe_top_k,
                "latent_moe_intermediate_size": (
                    args.latent_moe_intermediate_size
                ),
                "latent_moe_shared_experts": args.latent_moe_shared_experts,
                "latent_moe_residual_scale": args.latent_moe_residual_scale,
                "latent_moe_aux_loss_coef": args.latent_moe_aux_loss_coef,
                "latent_moe_z_loss_coef": args.latent_moe_z_loss_coef,
                "metrics_only": args.metrics_only,
                "lambda_score": args.lambda_score,
                "focal_alpha": effective_focal_alpha,
                "seed": args.seed,
            },
            resume="allow",
        )
    if is_main_process(rank):
        console.print(f"Logging to {args.log_dir}")

    global_step = 0
    best_f1 = 0.0
    start_epoch = 1
    start_micro_step = 0
    checkpoint_path = os.path.join(args.log_dir, "training_state.pt")

    if args.resume_from:
        checkpoint = load_training_checkpoint(
            args.resume_from, scorer, optimizer, scheduler, device
        )
        start_epoch = int(checkpoint["epoch"])
        start_micro_step = int(checkpoint["next_micro_step"])
        global_step = int(checkpoint["global_step"])
        best_f1 = float(checkpoint.get("best_f1", 0.0))
        if start_micro_step >= len(train_loader):
            start_epoch += 1
            start_micro_step = 0
        if is_main_process(rank):
            console.print(
                f"Resumed from {args.resume_from}: epoch={start_epoch}, "
                f"micro_step={start_micro_step}, global_step={global_step}"
            )

    for epoch in range(start_epoch, args.epochs + 1):
        if is_main_process(rank):
            console.print(f"=== Epoch {epoch}/{args.epochs} ===")

        # Set epoch for sampler (important for proper shuffling in DDP)
        if world_size > 1:
            train_sampler.set_epoch(epoch)
        elif effective_batch_sampler is not None:
            effective_batch_sampler.set_epoch(epoch)

        # Train
        def checkpoint_callback(step, next_micro_step):
            if (
                is_main_process(rank)
                and not args.metrics_only
                and args.checkpoint_steps > 0
                and step % args.checkpoint_steps == 0
            ):
                save_training_checkpoint(
                    checkpoint_path,
                    scorer,
                    optimizer,
                    scheduler,
                    epoch,
                    next_micro_step,
                    step,
                    best_f1,
                )

        global_step, completed_micro_steps = train_epoch(
            scorer,
            train_loader,
            optimizer,
            scheduler,
            epoch,
            writer,
            global_step,
            args.lambda_score,
            rank,
            args.compression_loss_type,
            effective_focal_alpha,
            args.focal_gamma,
            use_sample_level_aggregation,
            effective_batch_size,
            len(train_dataset),
            start_micro_step if epoch == start_epoch else 0,
            checkpoint_callback,
            wandb_run,
            args.max_grad_norm,
        )
        if is_main_process(rank) and not args.metrics_only:
            save_training_checkpoint(
                checkpoint_path,
                scorer,
                optimizer,
                scheduler,
                epoch,
                completed_micro_steps,
                global_step,
                best_f1,
            )
        start_micro_step = 0

        # Evaluate
        if is_main_process(rank):
            console.print("Evaluating on validation set...")

        val_metrics = evaluate(
            scorer,
            val_loader,
            threshold=args.threshold,
            lambda_score=args.lambda_score,
            device=device,
            rank=rank,
            compression_loss_type=args.compression_loss_type,
            focal_alpha=effective_focal_alpha,
            focal_gamma=args.focal_gamma,
        )

        # Log to tensorboard (only on main process)
        if is_main_process(rank):
            writer.add_scalar("val/loss", val_metrics["loss"], epoch)
            writer.add_scalar("val/compress_loss", val_metrics["compress_loss"], epoch)
            writer.add_scalar("val/score_loss", val_metrics["score_loss"], epoch)
            writer.add_scalar("val/accuracy", val_metrics["accuracy"], epoch)
            writer.add_scalar("val/precision", val_metrics["precision"], epoch)
            writer.add_scalar("val/recall", val_metrics["recall"], epoch)
            writer.add_scalar("val/f1", val_metrics["f1"], epoch)
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "validation/loss": val_metrics["loss"],
                        "validation/compress_loss": val_metrics["compress_loss"],
                        "validation/score_loss": val_metrics["score_loss"],
                        "validation/accuracy": val_metrics["accuracy"],
                        "validation/precision": val_metrics["precision"],
                        "validation/recall": val_metrics["recall"],
                        "validation/f1": val_metrics["f1"],
                        "validation/epoch": epoch,
                    },
                    step=global_step,
                )

            # Log to terminal
            console.print(
                f"Val - Loss: {val_metrics['loss']:.4f}, "
                f"C_Loss: {val_metrics['compress_loss']:.4f}, "
                f"S_Loss: {val_metrics['score_loss']:.4f}, "
                f"Acc: {val_metrics['accuracy']:.4f}, "
                f"Prec: {val_metrics['precision']:.4f}, "
                f"Rec: {val_metrics['recall']:.4f}, "
                f"F1: {val_metrics['f1']:.4f}"
            )

            metrics_payload = {
                key: float(value)
                for key, value in val_metrics.items()
                if isinstance(value, (int, float))
            }
            metrics_payload.update(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "total_parameters": total_params,
                    "trainable_parameters": trainable_params,
                    "duration_seconds": time.time() - run_started_at,
                }
            )
            metrics_path = f"{args.log_dir}/metrics.json"
            metrics_temporary_path = f"{metrics_path}.tmp"
            with open(metrics_temporary_path, "w", encoding="utf-8") as f:
                json.dump(metrics_payload, f, indent=2, ensure_ascii=False)
            os.replace(metrics_temporary_path, metrics_path)
            console.print(f"Saved validation metrics to {metrics_path}")

            # Save best model
            if val_metrics["f1"] > best_f1:
                best_f1 = val_metrics["f1"]
                if not args.metrics_only:
                    # Only final/confirmation runs need large analysis artifacts.
                    eval_out = f"{args.log_dir}/eval_with_token_scores.jsonl"
                    save_eval_with_token_scores(
                        model_without_ddp,
                        dataset,
                        val_dataset.indices,
                        tokenizer,
                        eval_out,
                        device,
                        rank,
                    )

                    best_model_path = f"{args.log_dir}/best_model.pt"
                    best_model_temporary_path = f"{best_model_path}.tmp"
                    torch.save(
                        model_without_ddp.state_dict(),
                        best_model_temporary_path,
                    )
                    os.replace(best_model_temporary_path, best_model_path)

                # Save model configuration to JSON file
                config_path = f"{args.log_dir}/model_config.json"
                model_config = {
                    "model_name": model_name,
                    "bottleneck": args.hidden_size,
                    "batch_size_per_device": args.batch_size,
                    "gradient_accumulation_steps": args.gradient_accumulation_steps,
                    "effective_batch_size": effective_batch_size,
                    "dynamic_padding": args.dynamic_padding,
                    "max_tokens_per_microbatch": args.max_tokens_per_microbatch,
                    "max_attention_elements_per_microbatch": (
                        args.max_attention_elements_per_microbatch
                    ),
                    "length_bucket_multiplier": args.length_bucket_multiplier,
                    "max_length": args.max_length,
                    "training_precision": (
                        "bf16_backbone_fp32_head"
                        if args.num_finetune_layers > 0
                        else "fp16_backbone_fp32_head"
                    ),
                    "dropout": args.dropout,
                    "num_finetune_layers": args.num_finetune_layers,
                    "num_fusion_layers": args.num_fusion_layers,
                    "num_heads": args.num_heads,
                    "use_multi_layer_fusion": args.use_multi_layer_fusion,
                    "last_layer_expansion_size": args.last_layer_expansion_size,
                    "last_layer_adapter_type": args.last_layer_adapter_type,
                    "last_layer_activation": args.last_layer_activation,
                    "last_layer_adapter_hidden_size": (
                        args.last_layer_adapter_hidden_size
                    ),
                    "last_layer_adapter_alpha": args.last_layer_adapter_alpha,
                    "backbone_stop_layer": args.backbone_stop_layer,
                    "attention_type": args.attention_type,
                    "lora_rank": args.lora_rank,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "latent_moe_position": args.latent_moe_position,
                    "latent_moe_variant": args.latent_moe_variant,
                    "latent_moe_alpha": args.latent_moe_alpha,
                    "latent_moe_base_experts": args.latent_moe_base_experts,
                    "latent_moe_top_k": args.latent_moe_top_k,
                    "latent_moe_intermediate_size": (
                        args.latent_moe_intermediate_size
                    ),
                    "latent_moe_shared_experts": args.latent_moe_shared_experts,
                    "latent_moe_residual_scale": args.latent_moe_residual_scale,
                    "latent_moe_aux_loss_coef": args.latent_moe_aux_loss_coef,
                    "latent_moe_z_loss_coef": args.latent_moe_z_loss_coef,
                    "learning_rate": args.lr,
                    "backbone_learning_rate": args.backbone_lr,
                    "max_grad_norm": args.max_grad_norm,
                    "warmup_ratio": args.warmup_ratio,
                    "scheduler_epochs": scheduler_epochs,
                    "early_layer_ratio": args.early_layer_ratio,
                    "middle_layer_ratio": args.middle_layer_ratio,
                    "compression_head_type": args.compression_head_type,
                    "compression_loss_type": args.compression_loss_type,
                    "focal_alpha": effective_focal_alpha,
                    "focal_alpha_auto": args.auto_focal_alpha,
                    "focal_gamma": args.focal_gamma,
                    "lambda_score": args.lambda_score,
                    "use_sample_level_aggregation": use_sample_level_aggregation,
                }
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(model_config, f, indent=2, ensure_ascii=False)
                if not args.metrics_only:
                    console.print(f"Saved best model with F1: {best_f1:.4f}")
                console.print(f"Saved model config to {config_path}")

    if is_main_process(rank):
        writer.close()
        if wandb_run is not None:
            wandb_run.finish()
        console.print("Training complete!")

    # Cleanup DDP
    cleanup_ddp()


if __name__ == "__main__":
    train_app()
