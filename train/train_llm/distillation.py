"""Utilities for offline CRF knowledge distillation.

The on-disk format uses packed NumPy arrays plus per-example offsets.  It is
compact, memory-mappable, and supports random access from DataLoader workers.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch


TARGET_FORMAT_VERSION = 1


def sha256_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def crf_forward_backward(
    emissions: torch.Tensor,
    mask: torch.Tensor,
    transitions: torch.Tensor,
    start_transitions: torch.Tensor,
    end_transitions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return node marginals, edge marginals, log-Z, and joint entropy.

    ``transitions[current, previous]`` follows ``CRFLayer``.  Returned edge
    marginals use the more readable ``[previous, current]`` orientation.
    Masks must be non-empty prefix masks.
    """

    emissions = emissions.float()
    transitions = transitions.float()
    start_transitions = start_transitions.float()
    end_transitions = end_transitions.float()
    mask = mask.bool()
    if emissions.ndim != 3:
        raise ValueError("emissions must have shape [batch, length, tags]")
    if not bool((mask.sum(dim=1) > 0).all()):
        raise ValueError("every CRF sequence must contain at least one token")

    _, sequence_length, _ = emissions.shape
    alpha = start_transitions + emissions[:, 0]
    alphas = [alpha]
    for position in range(1, sequence_length):
        scores = alpha.unsqueeze(1) + transitions.unsqueeze(0)
        next_alpha = torch.logsumexp(scores, dim=2) + emissions[:, position]
        alpha = torch.where(mask[:, position, None], next_alpha, alpha)
        alphas.append(alpha)
    alpha_tensor = torch.stack(alphas, dim=1)
    log_partition = torch.logsumexp(alpha + end_transitions, dim=1)

    beta = end_transitions.expand(emissions.size(0), -1)
    betas = [None] * sequence_length
    betas[-1] = beta
    for position in range(sequence_length - 2, -1, -1):
        current_terms = emissions[:, position + 1] + beta
        scores = transitions.unsqueeze(0) + current_terms.unsqueeze(2)
        previous_beta = torch.logsumexp(scores, dim=1)
        beta = torch.where(mask[:, position + 1, None], previous_beta, beta)
        betas[position] = beta
    beta_tensor = torch.stack(betas, dim=1)

    log_node = alpha_tensor + beta_tensor - log_partition[:, None, None]
    # Explicit normalization prevents small forward/backward round-off from
    # producing probabilities above one on long (8k-token) sequences.
    node_marginals = log_node.softmax(dim=-1) * mask[:, :, None]

    if sequence_length > 1:
        edge_parts = []
        transition_previous_current = transitions.transpose(0, 1)
        for position in range(1, sequence_length):
            log_edge = (
                alpha_tensor[:, position - 1, :, None]
                + transition_previous_current[None, :, :]
                + emissions[:, position, None, :]
                + beta_tensor[:, position, None, :]
                - log_partition[:, None, None]
            )
            edge_shape = log_edge.shape
            edge_parts.append(
                log_edge.reshape(edge_shape[0], -1)
                .softmax(dim=-1)
                .reshape(edge_shape)
                * mask[:, position, None, None]
            )
        edge_marginals = torch.stack(edge_parts, dim=1)
    else:
        edge_marginals = emissions.new_zeros(
            emissions.size(0), 0, emissions.size(2), emissions.size(2)
        )

    expected_score = (
        node_marginals[:, 0] * start_transitions[None, :]
    ).sum(dim=1)
    expected_score = expected_score + (
        node_marginals * emissions
    ).sum(dim=(1, 2))
    if sequence_length > 1:
        expected_score = expected_score + (
            edge_marginals * transitions.transpose(0, 1)[None, None]
        ).sum(dim=(1, 2, 3))
    lengths = mask.sum(dim=1).long()
    last_nodes = node_marginals.gather(
        1,
        (lengths - 1)[:, None, None].expand(-1, 1, emissions.size(2)),
    ).squeeze(1)
    expected_score = expected_score + (
        last_nodes * end_transitions[None, :]
    ).sum(dim=1)
    joint_entropy = (log_partition - expected_score).clamp_min(0.0)
    return node_marginals, edge_marginals, log_partition, joint_entropy


def crf_viterbi_decode(
    emissions: torch.Tensor,
    mask: torch.Tensor,
    transitions: torch.Tensor,
    start_transitions: torch.Tensor,
    end_transitions: torch.Tensor,
) -> torch.Tensor:
    """Viterbi decode using ``transitions[current, previous]``."""

    emissions = emissions.float()
    mask = mask.bool()
    score = start_transitions.float() + emissions[:, 0]
    backpointers = []
    for position in range(1, emissions.size(1)):
        candidate = (
            score[:, None, :] + transitions.float()[None, :, :]
        )
        best_score, best_previous = candidate.max(dim=2)
        next_score = best_score + emissions[:, position]
        score = torch.where(mask[:, position, None], next_score, score)
        backpointers.append(best_previous)

    lengths = mask.sum(dim=1).long()
    best_last = (score + end_transitions.float()).argmax(dim=1)
    paths = torch.zeros_like(mask, dtype=torch.long)
    for batch_index in range(emissions.size(0)):
        length = int(lengths[batch_index])
        tag = best_last[batch_index]
        paths[batch_index, length - 1] = tag
        for position in range(length - 1, 0, -1):
            tag = backpointers[position - 1][batch_index, tag]
            paths[batch_index, position - 1] = tag
    return paths


def token_kl_loss(
    teacher_probs: torch.Tensor,
    student_log_probs: torch.Tensor,
    mask: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    per_token = (
        teacher_probs
        * (teacher_probs.clamp_min(1e-8).log() - student_log_probs)
    ).sum(dim=-1)
    effective_weights = mask.float()
    if weights is not None:
        effective_weights = effective_weights * weights.float()
    loss = (per_token * effective_weights).sum() / effective_weights.sum().clamp_min(
        1.0
    )
    return loss.clamp_min(0.0)


def exact_crf_kl_loss(
    teacher_nodes: torch.Tensor,
    teacher_edges: torch.Tensor,
    teacher_entropy: torch.Tensor,
    student_log_partition: torch.Tensor,
    student_emissions: torch.Tensor,
    student_transitions: torch.Tensor,
    student_start: torch.Tensor,
    student_end: torch.Tensor,
    mask: torch.Tensor,
    sequence_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact ``KL(P_teacher || P_student)`` per sequence token."""

    expected_student_score = (
        teacher_nodes[:, 0] * student_start[None, :]
    ).sum(dim=1)
    expected_student_score = expected_student_score + (
        teacher_nodes * student_emissions
    ).sum(dim=(1, 2))
    if teacher_edges.size(1):
        expected_student_score = expected_student_score + (
            teacher_edges
            * student_transitions.transpose(0, 1)[None, None]
        ).sum(dim=(1, 2, 3))
    lengths = mask.sum(dim=1).long()
    last_nodes = teacher_nodes.gather(
        1,
        (lengths - 1)[:, None, None].expand(
            -1, 1, teacher_nodes.size(2)
        ),
    ).squeeze(1)
    expected_student_score = expected_student_score + (
        last_nodes * student_end[None, :]
    ).sum(dim=1)
    cross_entropy = student_log_partition - expected_student_score
    per_sequence = (cross_entropy - teacher_entropy).clamp_min(0.0)
    per_sequence = per_sequence / lengths.float().clamp_min(1.0)
    if sequence_weights is None:
        return per_sequence.mean()
    return (
        per_sequence * sequence_weights
    ).sum() / sequence_weights.sum().clamp_min(1.0)


class TeacherTargetStore:
    """Read-only random access to packed teacher targets."""

    def __init__(
        self,
        root: str,
        expected_samples: Optional[int] = None,
        expected_dataset_sha256: Optional[str] = None,
    ):
        self.root = Path(root)
        complete_path = self.root / "COMPLETE"
        if not complete_path.exists():
            raise RuntimeError(f"Teacher target store is incomplete: {self.root}")
        with open(self.root / "metadata.json", encoding="utf-8") as handle:
            self.metadata = json.load(handle)
        if self.metadata.get("format_version") != TARGET_FORMAT_VERSION:
            raise ValueError("Unsupported teacher target format")
        if (
            expected_samples is not None
            and self.metadata["sample_count"] != expected_samples
        ):
            raise ValueError(
                f"Teacher target sample count {self.metadata['sample_count']} "
                f"does not match dataset size {expected_samples}"
            )
        if (
            expected_dataset_sha256 is not None
            and self.metadata.get("dataset_sha256") != expected_dataset_sha256
        ):
            raise ValueError("Teacher targets were generated from a different dataset")

        self.offsets = np.load(self.root / "offsets.npy", mmap_mode="r")
        self.edge_offsets = np.load(
            self.root / "edge_offsets.npy", mmap_mode="r"
        )
        self.node_marginals = np.load(
            self.root / "node_marginals.npy", mmap_mode="r"
        )
        self.edge_marginals = np.load(
            self.root / "edge_marginals.npy", mmap_mode="r"
        )
        self.emissions = np.load(
            self.root / "emissions.npy", mmap_mode="r"
        )
        self.token_entropy = np.load(
            self.root / "token_entropy.npy", mmap_mode="r"
        )
        self.token_confidence = np.load(
            self.root / "token_confidence.npy", mmap_mode="r"
        )
        self.viterbi = np.load(self.root / "viterbi.npy", mmap_mode="r")
        self.sequence_stats = np.load(
            self.root / "sequence_stats.npy", mmap_mode="r"
        )
        crf = np.load(self.root / "crf_parameters.npz")
        self.transitions = torch.from_numpy(
            np.array(crf["transitions"], copy=True)
        ).float()
        self.start_transitions = torch.from_numpy(
            np.array(crf["start_transitions"], copy=True)
        ).float()
        self.end_transitions = torch.from_numpy(
            np.array(crf["end_transitions"], copy=True)
        ).float()

    def __len__(self) -> int:
        return int(self.metadata["sample_count"])

    @staticmethod
    def _tensor(array: np.ndarray, dtype: Optional[torch.dtype] = None):
        result = torch.from_numpy(np.array(array, copy=True))
        return result.to(dtype=dtype) if dtype is not None else result

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        edge_start = int(self.edge_offsets[index])
        edge_end = int(self.edge_offsets[index + 1])
        stats = self.sequence_stats[index]
        return {
            "teacher_node_marginals": self._tensor(
                self.node_marginals[start:end], torch.float32
            ),
            "teacher_edge_marginals": self._tensor(
                self.edge_marginals[edge_start:edge_end], torch.float32
            ),
            "teacher_emissions": self._tensor(
                self.emissions[start:end], torch.float32
            ),
            "teacher_token_entropy": self._tensor(
                self.token_entropy[start:end], torch.float32
            ),
            "teacher_token_confidence": self._tensor(
                self.token_confidence[start:end], torch.float32
            ),
            "teacher_viterbi": self._tensor(
                self.viterbi[start:end], torch.long
            ),
            "teacher_log_partition": torch.tensor(
                float(stats[0]), dtype=torch.float32
            ),
            "teacher_sequence_entropy": torch.tensor(
                float(stats[1]), dtype=torch.float32
            ),
            "teacher_score_probability": torch.tensor(
                float(stats[2]), dtype=torch.float32
            ),
            "teacher_crf_transitions": self.transitions,
            "teacher_crf_start": self.start_transitions,
            "teacher_crf_end": self.end_transitions,
        }


def normalized_token_entropy(probabilities: torch.Tensor) -> torch.Tensor:
    entropy = -(
        probabilities * probabilities.clamp_min(1e-8).log()
    ).sum(dim=-1)
    return entropy / math.log(probabilities.size(-1))
