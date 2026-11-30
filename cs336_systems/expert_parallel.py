"""Boilerplate for expert parallelism in mixture-of-experts models."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn


@dataclass
class DispatchResult:
    """Metadata and tensors produced by expert-parallel token dispatch.

    ``tokens`` are the received token copies, grouped by destination rank and
    local expert. The remaining fields are needed to run local experts and to
    reconstruct the original token layout during combine.
    """

    tokens: torch.Tensor
    local_expert_indices: torch.Tensor
    routing_weights: torch.Tensor
    source_token_indices: torch.Tensor
    source_ranks: torch.Tensor
    input_splits: tuple[int, ...]
    output_splits: tuple[int, ...]
    original_shape: tuple[int, ...]


class ExpertParallelMoE(nn.Module):
    """Starter interface for an MoE with experts distributed across ranks.

    The intended forward pass is:

    1. Run a replicated router and select ``top_k`` global expert IDs.
    2. Dispatch token copies to the ranks owning those experts.
    3. Run only the local experts on each rank.
    4. Return expert outputs to the source ranks and combine them.

    Start with ``top_k=1`` and CPU/Gloo before adding top-k routing or padded
    and grouped expert computation.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        expert_size: int,
        *,
        top_k: int = 1,
        group=None,
    ):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be positive")
        if hidden_size < 1 or expert_size < 1:
            raise ValueError("hidden_size and expert_size must be positive")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")

        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.expert_size = expert_size
        self.top_k = top_k
        self.group = group

        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)

        if self.num_experts % self.world_size != 0:
            raise ValueError("num_experts must be divisible by world_size")

        self.experts_per_rank = self.num_experts // self.world_size

        # Define the replicated router and this rank's local experts.
        self.router = nn.Linear(self.hidden_size, self.num_experts)
        self.local_experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.hidden_size, self.expert_size),
                nn.GELU(),
                nn.Linear(self.expert_size, self.hidden_size),
            ) for _ in range(self.experts_per_rank)
        )

        # Determine expert ownership from the process-group size.
        self.expert_map = {}
        idx, rank = 0, 0

        while idx < self.num_experts:
            self.expert_map[idx] = rank
            idx += 1

            if idx % self.experts_per_rank == 0:
                rank += 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Route ``x`` through distributed experts and preserve its shape."""
        # TODO: route, dispatch, run local experts, combine, and reshape.
        raise NotImplementedError


def dispatch_tokens(
    tokens: torch.Tensor,
    expert_indices: torch.Tensor,
    routing_weights: torch.Tensor,
    *,
    num_experts: int,
    group=None,
) -> DispatchResult:
    """Dispatch routed token copies to the ranks owning their experts.

    Args:
        tokens: Input tokens with shape ``[..., hidden_size]``.
        expert_indices: Global expert IDs with shape ``[..., top_k]``.
        routing_weights: Weight for each selected expert, same shape as
            ``expert_indices``.
        num_experts: Total number of experts across all ranks.
        group: Expert-parallel process group, using Gloo for CPU exercises.

    TODO: flatten tokens, determine expert owner ranks, exchange token counts,
    perform all-to-all, and return enough metadata for ``combine_expert_outputs``.
    """
    raise NotImplementedError


def combine_expert_outputs(
    expert_outputs: torch.Tensor,
    dispatch: DispatchResult,
    *,
    group=None,
) -> torch.Tensor:
    """Return expert outputs to source ranks and combine them by token.

    ``expert_outputs`` must correspond row-for-row with ``dispatch.tokens``.
    The implementation should reverse the dispatch all-to-all, multiply by
    routing weights, scatter-add top-k contributions, and restore the original
    input shape.
    """
    raise NotImplementedError
