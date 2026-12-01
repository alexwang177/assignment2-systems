"""Boilerplate for expert parallelism in mixture-of-experts models."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single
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
        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.local_experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.hidden_size, self.expert_size, bias=False),
                nn.GELU(),
                nn.Linear(self.expert_size, self.hidden_size, bias=False),
            ) for _ in range(self.experts_per_rank)
        )

        # Determine expert ownership from the process-group size.
        self.expert_id_to_rank = {}
        idx, rank = 0, 0

        while idx < self.num_experts:
            self.expert_id_to_rank[idx] = rank
            idx += 1

            if idx % self.experts_per_rank == 0:
                rank += 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Route ``x`` through distributed experts and preserve its shape."""
        # TODO: compute replicated router logits and top-k expert assignments.
        router_logits = self.router(x)                 # [..., num_tokens, num_experts]
        router_probs = torch.softmax(router_logits, dim=-1)    # [..., num_tokens, num_experts]
        topk_probs, topk_indices = torch.topk(
            router_probs,
            k=self.top_k,
            dim=-1,
        ) # both are [..., num_tokens, top_k]

        # TODO: call dispatch_tokens() with tokens, global expert IDs, and weights.
        dispatch_result = dispatch_tokens(
            tokens=x,
            expert_indices=topk_indices,
            routing_weights=topk_probs,
            num_experts=self.num_experts,
            group=self.group
        )

        # TODO: run each local expert on its assigned received tokens.
        expert_outputs = torch.zeros_like(dispatch_result.tokens) # [received_rows]

        for local_expert_id, local_expert in enumerate(self.local_experts):
            mask = dispatch_result.local_expert_indices == local_expert_id      # [received_rows]

            selected_tokens = dispatch_result.tokens[mask] # [received_rows, hidden_size]
            selected_outputs = local_expert(selected_tokens)     # [received_rows, hidden_size]

            expert_outputs[mask] = selected_outputs  # [received_rows, hidden_size]

        # TODO: call combine_expert_outputs() to reverse dispatch and combine.
        return combine_expert_outputs(
            expert_outputs=expert_outputs,
            dispatch=dispatch_result,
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
    # Flatten
    original_shape = tokens.shape
    flat_tokens = tokens.reshape(-1, tokens.shape[-1])                              # [all_tokens, hidden_size]
    flat_expert_indices = expert_indices.reshape(-1, expert_indices.shape[-1])      # [all_tokens, top_k]
    flat_routing_weights = routing_weights.reshape(-1, routing_weights.shape[-1])   # [all_tokens, top_k]

    # Determine each expert's owning rank
    current_rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    experts_per_rank = num_experts // world_size
    owners = flat_expert_indices // experts_per_rank # [all_tokens, top_k]

    source_token_indices = torch.arange(
        flat_tokens.shape[0],
        device=tokens.device,
    ).unsqueeze(1).expand_as(flat_expert_indices) # [all_tokens, top_k]

    top_k = flat_expert_indices.shape[1]

    assignment_tokens = (
        flat_tokens.unsqueeze(1)            # [all_tokens, 1, hidden_size]
        .expand(-1, top_k, -1)              # [all_tokens, top_k, hidden_size]
        .reshape(-1, flat_tokens.shape[-1]) # [all_tokens * top_k, hidden_size]
    ) # one row for each token-expert pair

    assignment_experts = flat_expert_indices.reshape(-1)  # [all_tokens * top_k]
    assignment_weights = flat_routing_weights.reshape(-1) # [all_tokens * top_k]
    assignment_owners = owners.reshape(-1)                # [all_tokens * top_k]
    assignment_token_indices = source_token_indices.reshape(-1) # [all_tokens * top_k]

    # Sort all assignments by destination rank
    sort_order = torch.argsort(assignment_owners)

    assignment_tokens = assignment_tokens[sort_order]       # hidden representation for each token-expert pair
    assignment_experts = assignment_experts[sort_order]     # global expert id for each token-expert pair
    assignment_weights = assignment_weights[sort_order]     # routing weight for each token-expert pair
    assignment_owners = assignment_owners[sort_order]       # rank owner for each token-expert pair
    assignment_token_indices = assignment_token_indices[sort_order] # original token index for each token-expert pair

    assignment_source_ranks = torch.full(
        (assignment_experts.shape[0],),
        current_rank,
        dtype=torch.long,
        device=assignment_experts.device
    ) # [all_tokens * top_k]

    # ``tokens_per_rank[r]`` is how many assignment rows *this rank* sends
    # to destination rank ``r``. It is local information, not a global total.
    tokens_per_rank = torch.bincount(
        assignment_owners,
        minlength=world_size,
    )  # [world_size]
    input_split_sizes = tokens_per_rank.tolist()  # rows this rank sends to each rank

    # Every rank calls this collective. Each rank sends one count to every
    # rank, so receivers can learn how many rows they will receive.
    received_counts = torch.empty_like(tokens_per_rank)  # [world_size]
    received_counts = all_to_all_single(
        received_counts,
        tokens_per_rank,
        # The count exchange sends exactly one scalar per rank pair.
        output_split_sizes=[1] * world_size,
        input_split_sizes=[1] * world_size,
        group=group,
    )

    # ``received_counts[r]`` is how many rows this rank receives from source
    # rank ``r``. This is also local information, used to allocate the local
    # receive buffer for the real token all-to-all.
    output_split_sizes = received_counts.tolist()  # rows this rank receives from each rank

    # Example: output splits [2, 1] means this rank receives 2 rows from rank
    # 0 and 1 row from rank 1, so its local receive buffer has 3 rows.
    received_tokens = assignment_tokens.new_empty(
        (sum(output_split_sizes), assignment_tokens.shape[-1])
    )  # [rows_received, hidden_size]

    # The first argument is this rank's local output buffer. The second is
    # this rank's local input buffer. The collective redistributes the input
    # chunks, but does not create one global buffer on every rank.
    received_tokens = all_to_all_single(
        received_tokens,        # [rows_received, hidden_size]
        assignment_tokens,      # [rows_sent, hidden_size]
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    # TODO: apply the same all-to-all to assignment_experts so received rows
    # carry their global expert IDs.
    received_experts = torch.empty(
        sum(output_split_sizes),
        device=assignment_experts.device,
        dtype=assignment_experts.dtype,
    )
    received_experts = all_to_all_single(
        received_experts,
        assignment_experts,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    # TODO: apply the same all-to-all to assignment_weights.
    received_weights = torch.empty(
        sum(output_split_sizes),
        device=assignment_weights.device,
        dtype=assignment_weights.dtype,
    )
    received_weights = all_to_all_single(
        received_weights,
        assignment_weights,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    # TODO: apply the same all-to-all to assignment_token_indices.
    received_token_indices = torch.empty(
        sum(output_split_sizes),
        device=assignment_token_indices.device,
        dtype=assignment_token_indices.dtype,
    )
    received_token_indices = all_to_all_single(
        received_token_indices,
        assignment_token_indices,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    # TODO: create source_ranks for the received rows so combine knows where
    # each expert output must be returned.
    received_source_ranks = torch.empty(
       sum(output_split_sizes),
       dtype=assignment_source_ranks.dtype,
       device=assignment_source_ranks.device,
   )

    received_source_ranks = all_to_all_single(
        received_source_ranks,
        assignment_source_ranks,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )

    # TODO: convert received global expert IDs to local expert indices.
    received_local_experts = received_experts % experts_per_rank

    # TODO: return DispatchResult with received tokens and all metadata.
    return DispatchResult(
        tokens=received_tokens,
        local_expert_indices=received_local_experts,
        routing_weights=received_weights,
        source_token_indices=received_token_indices,
        source_ranks=received_source_ranks,
        input_splits=tuple(input_split_sizes),
        output_splits=tuple(output_split_sizes),
        original_shape=tuple(original_shape),
    )


def combine_expert_outputs(
    expert_outputs: torch.Tensor, # [received_rows, hidden_size]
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
    # TODO: determine the reverse all-to-all split sizes from dispatch metadata.
    # input_splits  = rows this rank originally sent to each destination
    # output_splits = rows this rank received from each source

    reverse_input_split_sizes = list(dispatch.output_splits)
    # [world_size]: rows this rank sends back to each source rank

    reverse_output_split_sizes = list(dispatch.input_splits)
    # [world_size]: rows this rank receives back from each destination rank

    # TODO: multiply expert_outputs by dispatch.routing_weights.
    # expert_outputs:                 [received_rows, hidden_size]
    # dispatch.routing_weights:       [received_rows]
    # dispatch.routing_weights[..., None]: [received_rows, 1]
    expert_outputs = expert_outputs * dispatch.routing_weights[..., None]
    # expert_outputs:                 [received_rows, hidden_size]

    # TODO: reverse the token all-to-all so outputs return to source ranks.
    returned_outputs = expert_outputs.new_empty(
        (sum(reverse_output_split_sizes), expert_outputs.shape[-1])
    )
    # returned_outputs: [rows_returned_to_this_source_rank, hidden_size]

    returned_outputs = all_to_all_single(
        returned_outputs,  # [rows_returned_to_this_source_rank, hidden_size]
        expert_outputs,    # [received_rows, hidden_size]
        output_split_sizes=reverse_output_split_sizes,
        input_split_sizes=reverse_input_split_sizes,
        group=group,
    )

    # TODO: reverse the metadata all-to-all if needed for reconstruction.
    returned_token_indices = torch.empty(
        sum(reverse_output_split_sizes),
        device=dispatch.source_token_indices.device,
        dtype=dispatch.source_token_indices.dtype,
    )
    # returned_token_indices: [rows_returned_to_this_source_rank]

    returned_token_indices = all_to_all_single(
        returned_token_indices,       # [rows_returned_to_this_source_rank]
        dispatch.source_token_indices,  # [received_rows]
        output_split_sizes=reverse_output_split_sizes,
        input_split_sizes=reverse_input_split_sizes,
        group=group,
    )

    # TODO: scatter-add returned outputs using source_token_indices, because
    # top-k routing can produce multiple outputs for one original token.
    num_tokens = prod(dispatch.original_shape[:-1])
    # num_tokens: scalar integer; product of all dimensions except hidden_size
    # Example: original_shape [batch, sequence, hidden] = [2, 3, 4] → 6

    hidden_size = returned_outputs.shape[-1]
    # hidden_size: scalar integer; example → 4

    combined_flat = torch.zeros(
        (num_tokens, hidden_size),
        dtype=returned_outputs.dtype,
        device=returned_outputs.device,
    )
    # combined_flat: [num_tokens, hidden_size]

    scatter_indices = returned_token_indices.unsqueeze(-1).expand(-1, hidden_size)
    # returned_token_indices: [rows_returned_to_this_source_rank]
    # unsqueeze(-1):          [rows_returned_to_this_source_rank, 1]
    # expand:                 [rows_returned_to_this_source_rank, hidden_size]
    # Example with hidden_size=3 and returned indices [0, 2]:
    # scatter_indices = [[0, 0, 0],
    #                    [2, 2, 2]]

    combined_flat = torch.scatter_add(
        combined_flat,       # [num_tokens, hidden_size]
        dim=0,
        index=scatter_indices,  # [rows_returned_to_this_source_rank, hidden_size]
        src=returned_outputs,   # [rows_returned_to_this_source_rank, hidden_size]
    )
    # combined_flat: [num_tokens, hidden_size]
    # Example:
    # returned_outputs = [[10, 20, 30],
    #                     [ 1,  2,  3]]
    # scatter_indices  = [[ 0,  0,  0],
    #                     [ 2,  2,  2]]
    # Starting from three zero rows, scatter_add produces:
    # combined_flat = [[10, 20, 30],
    #                  [ 0,  0,  0],
    #                  [ 1,  2,  3]]
    # If two rows have token index 0, both rows are added to combined_flat[0].

    # TODO: reshape the combined tensor back to dispatch.original_shape.
    return combined_flat.reshape(dispatch.original_shape)
