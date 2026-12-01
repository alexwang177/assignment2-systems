"""A learning-oriented expert-parallel Mixture-of-Experts implementation.

The implementation uses a simple, variable-size all-to-all dispatch:

    router → top-k assignments → pack by destination rank
    → all-to-all → local experts → reverse all-to-all
    → scatter-add by original token index

It intentionally keeps the local expert computation as a Python loop. Production
implementations replace that loop with padded batched GEMM or grouped GEMM.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.nn.functional import all_to_all_single


@dataclass
class DispatchResult:
    """Data returned after tokens have been dispatched to expert-owning ranks.

    Every row in these tensors represents one token-expert assignment. For
    top-k routing, an original token appears up to ``k`` times.
    """

    tokens: torch.Tensor
    # [received_rows, hidden_size]
    # Token hidden states received by this rank.

    local_expert_indices: torch.Tensor
    # [received_rows]
    # Local expert index for each received token row.

    routing_weights: torch.Tensor
    # [received_rows]
    # Routing weight associated with each received token row.

    source_token_indices: torch.Tensor
    # [received_rows]
    # Original flattened token index on the source rank.

    source_ranks: torch.Tensor
    # [received_rows]
    # Rank from which each received token originated.

    input_splits: tuple[int, ...]
    # Rows this rank originally sent to each destination rank.

    output_splits: tuple[int, ...]
    # Rows this rank received from each source rank.

    original_shape: tuple[int, ...]
    # Shape of the input before flattening, e.g. (batch, sequence, hidden).


class ExpertParallelMoE(nn.Module):
    """An MoE layer whose experts are sharded across a process group.

    Expert ownership is contiguous. For example, with four experts and two
    ranks:

        rank 0 owns global experts 0 and 1
        rank 1 owns global experts 2 and 3

    The router is replicated on every rank. Each rank routes its local input
    tokens, sends token copies to the owning ranks, runs its local experts, and
    receives the expert outputs back.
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

        # The process group must already be initialized. ``rank`` and
        # ``world_size`` are ranks within the supplied expert-parallel group.
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)

        if self.num_experts % self.world_size != 0:
            raise ValueError("num_experts must be divisible by world_size")

        self.experts_per_rank = self.num_experts // self.world_size

        # The router is replicated: every rank can choose any global expert.
        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)

        # Only construct the experts owned by this rank. Local expert index 0
        # corresponds to global expert rank * experts_per_rank.
        self.local_experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.hidden_size, self.expert_size, bias=False),
                nn.GELU(),
                nn.Linear(self.expert_size, self.hidden_size, bias=False),
            )
            for _ in range(self.experts_per_rank)
        )

        # This mapping is useful for understanding ownership and debugging.
        self.expert_id_to_rank = {
            expert_id: expert_id // self.experts_per_rank
            for expert_id in range(self.num_experts)
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Route ``x`` through distributed experts and preserve its shape."""
        # x: [..., hidden_size]
        # Router output: [..., num_experts].
        router_logits = self.router(x)
        router_probs = torch.softmax(router_logits, dim=-1)

        # Each token selects top_k global experts. Both tensors have shape
        # [..., top_k], where the leading dimensions identify the token.
        topk_probs, topk_indices = torch.topk(
            router_probs,
            k=self.top_k,
            dim=-1,
        )

        # Dispatch creates one received row per token-expert assignment.
        dispatch = dispatch_tokens(
            tokens=x,
            expert_indices=topk_indices,
            routing_weights=topk_probs,
            num_experts=self.num_experts,
            group=self.group,
        )

        # dispatch.tokens: [received_rows, hidden_size]
        # dispatch.local_expert_indices: [received_rows]
        expert_outputs = torch.zeros_like(dispatch.tokens)

        # Run each local expert on its assigned rows. Since dispatch has
        # flattened token-expert assignments, only one mask is needed.
        for local_expert_id, local_expert in enumerate(self.local_experts):
            mask = dispatch.local_expert_indices == local_expert_id
            selected_tokens = dispatch.tokens[mask]
            selected_outputs = local_expert(selected_tokens)
            expert_outputs[mask] = selected_outputs

        # Combine applies routing weights, reverses the all-to-all, accumulates
        # top-k contributions, and restores x's original shape.
        return combine_expert_outputs(
            expert_outputs=expert_outputs,
            dispatch=dispatch,
            group=self.group,
        )


def dispatch_tokens(
    tokens: torch.Tensor,
    expert_indices: torch.Tensor,
    routing_weights: torch.Tensor,
    *,
    num_experts: int,
    group=None,
) -> DispatchResult:
    """Send token copies to the ranks owning their selected experts.

    ``tokens`` has shape ``[..., hidden_size]``. The routing tensors have shape
    ``[..., top_k]``. The leading dimensions are flattened into one token
    dimension, then every token is repeated once per selected expert.
    """
    original_shape = tuple(tokens.shape)

    # Flatten leading token dimensions while preserving hidden_size.
    flat_tokens = tokens.reshape(-1, tokens.shape[-1])
    # [num_tokens, hidden_size]
    flat_expert_indices = expert_indices.reshape(-1, expert_indices.shape[-1])
    # [num_tokens, top_k]
    flat_routing_weights = routing_weights.reshape(
        -1, routing_weights.shape[-1]
    )
    # [num_tokens, top_k]

    current_rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    if num_experts % world_size != 0:
        raise ValueError("num_experts must be divisible by world_size")
    experts_per_rank = num_experts // world_size

    # With contiguous ownership, global expert e belongs to rank
    # floor(e / experts_per_rank).
    owners = flat_expert_indices // experts_per_rank
    # [num_tokens, top_k]

    # Store the original flattened token index for every selected expert.
    source_token_indices = torch.arange(
        flat_tokens.shape[0],
        device=tokens.device,
    ).unsqueeze(1).expand_as(flat_expert_indices)
    # [num_tokens, top_k]

    top_k = flat_expert_indices.shape[1]

    # Repeat each token top_k times, creating one row per token-expert pair.
    assignment_tokens = (
        flat_tokens.unsqueeze(1)       # [num_tokens, 1, hidden_size]
        .expand(-1, top_k, -1)          # [num_tokens, top_k, hidden_size]
        .reshape(-1, flat_tokens.shape[-1])
    )
    # [num_assignments, hidden_size], where num_assignments=num_tokens*top_k

    assignment_experts = flat_expert_indices.reshape(-1)
    # [num_assignments]
    assignment_weights = flat_routing_weights.reshape(-1)
    # [num_assignments]
    assignment_owners = owners.reshape(-1)
    # [num_assignments]
    assignment_token_indices = source_token_indices.reshape(-1)
    # [num_assignments]

    # Pack rows by destination rank. Applying the same permutation to every
    # tensor preserves the alignment of tokens and all their metadata.
    sort_order = torch.argsort(assignment_owners)
    assignment_tokens = assignment_tokens[sort_order]
    assignment_experts = assignment_experts[sort_order]
    assignment_weights = assignment_weights[sort_order]
    assignment_owners = assignment_owners[sort_order]
    assignment_token_indices = assignment_token_indices[sort_order]

    # Every assignment currently lives on current_rank. This metadata is
    # constant per local call, but must travel with the rows to the receiver.
    assignment_source_ranks = torch.full(
        (assignment_experts.shape[0],),
        current_rank,
        dtype=torch.long,
        device=assignment_experts.device,
    )
    # [num_assignments]

    # input_split_sizes[r] is how many rows this rank sends to rank r.
    tokens_per_rank = torch.bincount(
        assignment_owners,
        minlength=world_size,
    )
    input_split_sizes = tokens_per_rank.tolist()
    # [world_size] as a Python list

    # First exchange counts. Each rank sends one count to every rank, allowing
    # each receiver to determine its output split sizes.
    received_counts = all_to_all_single(
        torch.empty_like(tokens_per_rank),
        tokens_per_rank,
        output_split_sizes=[1] * world_size,
        input_split_sizes=[1] * world_size,
        group=group,
    )
    output_split_sizes = received_counts.tolist()
    # output_split_sizes[r] is how many rows this rank receives from rank r.

    received_rows = sum(output_split_sizes)
    received_tokens = assignment_tokens.new_empty(
        (received_rows, assignment_tokens.shape[-1])
    )
    # [received_rows, hidden_size]

    # The functional collective returns the output tensor and has an autograd
    # rule. The low-level count exchange above carries integer metadata only.
    received_tokens = all_to_all_single(
        received_tokens,
        assignment_tokens,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    # Exchange metadata with exactly the same split sizes and row ordering.
    received_experts = all_to_all_single(
        torch.empty(
            received_rows,
            dtype=assignment_experts.dtype,
            device=assignment_experts.device,
        ),
        assignment_experts,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    received_weights = all_to_all_single(
        torch.empty(
            received_rows,
            dtype=assignment_weights.dtype,
            device=assignment_weights.device,
        ),
        assignment_weights,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    received_token_indices = all_to_all_single(
        torch.empty(
            received_rows,
            dtype=assignment_token_indices.dtype,
            device=assignment_token_indices.device,
        ),
        assignment_token_indices,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    received_source_ranks = all_to_all_single(
        torch.empty(
            received_rows,
            dtype=assignment_source_ranks.dtype,
            device=assignment_source_ranks.device,
        ),
        assignment_source_ranks,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    # Convert each received global expert ID to the local index in this rank's
    # ModuleList. With contiguous ownership, this is a modulo operation.
    received_local_experts = received_experts % experts_per_rank

    return DispatchResult(
        tokens=received_tokens,
        local_expert_indices=received_local_experts,
        routing_weights=received_weights,
        source_token_indices=received_token_indices,
        source_ranks=received_source_ranks,
        input_splits=tuple(input_split_sizes),
        output_splits=tuple(output_split_sizes),
        original_shape=original_shape,
    )


def combine_expert_outputs(
    expert_outputs: torch.Tensor,
    dispatch: DispatchResult,
    *,
    group=None,
) -> torch.Tensor:
    """Return expert outputs and combine them in original token order.

    The dispatch all-to-all sent rows from source ranks to expert-owning ranks.
    This function performs the reverse communication, then scatter-adds rows
    belonging to the same original token. Scatter-add is necessary for top-k
    routing because one token can produce multiple expert outputs.
    """
    # Forward dispatch used:
    #   input_splits  = rows sent to each destination rank
    #   output_splits = rows received from each source rank
    # Reverse communication swaps these roles.
    reverse_input_split_sizes = list(dispatch.output_splits)
    reverse_output_split_sizes = list(dispatch.input_splits)

    # Apply the routing gate before returning the expert result.
    # expert_outputs: [received_rows, hidden_size]
    # routing_weights: [received_rows]
    expert_outputs = expert_outputs * dispatch.routing_weights[..., None]
    # expert_outputs: [received_rows, hidden_size]

    returned_rows = sum(reverse_output_split_sizes)
    returned_outputs = all_to_all_single(
        expert_outputs.new_empty((returned_rows, expert_outputs.shape[-1])),
        expert_outputs,
        output_split_sizes=reverse_output_split_sizes,
        input_split_sizes=reverse_input_split_sizes,
        group=group,
    )
    # returned_outputs: [rows_returned_to_this_source_rank, hidden_size]

    # Return original token indices using the same reverse communication. The
    # indices are metadata, so their integer dtype is preserved.
    returned_token_indices = all_to_all_single(
        dispatch.source_token_indices.new_empty((returned_rows,)),
        dispatch.source_token_indices,
        output_split_sizes=reverse_output_split_sizes,
        input_split_sizes=reverse_input_split_sizes,
        group=group,
    )
    # returned_token_indices: [rows_returned_to_this_source_rank]

    num_tokens = prod(dispatch.original_shape[:-1])
    hidden_size = returned_outputs.shape[-1]

    combined_flat = torch.zeros(
        (num_tokens, hidden_size),
        dtype=returned_outputs.dtype,
        device=returned_outputs.device,
    )
    # combined_flat: [num_tokens, hidden_size]

    scatter_indices = returned_token_indices.unsqueeze(-1).expand(
        -1, hidden_size
    )
    # returned_token_indices: [returned_rows]
    # unsqueeze:              [returned_rows, 1]
    # expand:                 [returned_rows, hidden_size]
    # Example for returned indices [0, 2] and hidden_size=3:
    # [[0, 0, 0],
    #  [2, 2, 2]]

    combined_flat = torch.scatter_add(
        combined_flat,
        dim=0,
        index=scatter_indices,
        src=returned_outputs,
    )
    # combined_flat: [num_tokens, hidden_size]
    # If two returned rows have token index 0, both are added to row 0.

    return combined_flat.reshape(dispatch.original_shape)
