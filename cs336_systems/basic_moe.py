"""Starter interface for a single-process mixture-of-experts layer."""

from __future__ import annotations

import torch
from torch import nn


class BasicMoE(nn.Module):
    """A local MoE whose routing and expert computation are left to the learner.

    Begin with top-1 routing. All experts should remain on the current process;
    expert parallelism can be added later using the same logical stages.
    """

    def __init__(self, num_experts: int, hidden_size: int, expert_size: int, *, top_k: int = 1):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.expert_size = expert_size
        self.top_k = top_k

        # Define the router and the collection of expert MLPs.
        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, expert_size, bias=False),
                    nn.GELU(),
                    nn.Linear(expert_size, hidden_size, bias=False),
                ) 
                for _ in range(self.num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Route tokens through local experts and combine their outputs."""
        # Compute routing scores, dispatch tokens, and combine expert outputs.
        router_logits = self.router(x)               # [..., num_tokens, num_experts]
        router_probs = torch.softmax(router_logits, dim=-1)  # [..., num_tokens, num_experts]

        # Top-k routing
        topk_probs, topk_indices = torch.topk(
            router_probs,
            k=self.top_k,
            dim=-1,
        ) # both are [..., num_tokens, top_k]

        # Dispatch
        output = torch.zeros_like(x)

        for expert_id, expert in enumerate(self.experts):
            assignment_mask = topk_indices == expert_id # [..., num_tokens, top_k]
            token_mask = assignment_mask.any(dim=-1)    # [..., num_tokens] -- does each token use the current expert or not?

            selected_tokens = x[token_mask]                   # [some_tokens, hidden_size]
            selected_outputs = expert(selected_tokens)  # [some_tokens, hidden_size]

            selected_weights = topk_probs[assignment_mask]     # [some_tokens]
            selected_outputs = selected_outputs * selected_weights[..., None] # [some_tokens, hidden_size] x [some_tokens, 1]

            output[token_mask] += selected_outputs             # [..., num_tokens, hidden_size]

        return output
