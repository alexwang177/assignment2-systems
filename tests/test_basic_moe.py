"""Behavioral tests for the single-process, top-1 BasicMoE."""

import torch
from torch import nn

from cs336_systems.basic_moe import BasicMoE


class _ScaleExpert(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


def _make_two_expert_moe() -> BasicMoE:
    moe = BasicMoE(num_experts=2, hidden_size=2, expert_size=4)
    with torch.no_grad():
        # [1, 0] routes to expert 0 and [0, 1] routes to expert 1.
        moe.router.weight.copy_(torch.tensor([[10.0, -10.0], [-10.0, 10.0]]))
    moe.experts = nn.ModuleList([_ScaleExpert(2.0), _ScaleExpert(3.0)])
    return moe


def test_basic_moe_routes_tokens_to_the_selected_expert():
    moe = _make_two_expert_moe()
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    with torch.no_grad():
        logits = moe.router(x)
        indices = logits.argmax(dim=-1)
        probabilities = logits.softmax(dim=-1)
        gates = probabilities.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
        expected = torch.stack([2.0 * x[0], 3.0 * x[1]]) * gates[:, None]

    actual = moe(x)

    assert torch.allclose(actual, expected)


def test_basic_moe_topk_selects_and_combines_multiple_experts():
    moe = BasicMoE(num_experts=3, hidden_size=3, expert_size=4, top_k=2)
    with torch.no_grad():
        moe.router.weight.copy_(
            torch.tensor(
                [
                    [3.0, 1.0, 2.0],
                    [2.0, 3.0, 1.0],
                    [1.0, 2.0, 3.0],
                ]
            )
        )
    moe.experts = nn.ModuleList([_ScaleExpert(1.0), _ScaleExpert(2.0), _ScaleExpert(3.0)])
    x = torch.eye(3)

    with torch.no_grad():
        logits = moe.router(x)
        probabilities = logits.softmax(dim=-1)
        topk_probs, topk_indices = probabilities.topk(k=2, dim=-1)
        expected = torch.zeros_like(x)
        for token_index in range(x.shape[0]):
            for slot in range(2):
                expert_index = topk_indices[token_index, slot]
                expected[token_index] += (
                    topk_probs[token_index, slot]
                    * moe.experts[expert_index](x[token_index])
                )

    actual = moe(x)

    assert torch.equal(topk_indices, torch.tensor([[0, 1], [1, 2], [2, 0]]))
    assert torch.allclose(actual, expected)


def test_basic_moe_preserves_leading_dimensions_and_hidden_size():
    moe = BasicMoE(num_experts=3, hidden_size=4, expert_size=8)
    x = torch.randn(2, 5, 4)

    output = moe(x)

    assert output.shape == x.shape


def test_basic_moe_handles_an_expert_receiving_no_tokens():
    moe = BasicMoE(num_experts=3, hidden_size=4, expert_size=8)
    x = torch.ones(6, 4)

    with torch.no_grad():
        moe.router.weight.zero_()

    output = moe(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_basic_moe_backpropagates_through_router_and_selected_experts():
    torch.manual_seed(0)
    moe = BasicMoE(num_experts=3, hidden_size=4, expert_size=8)
    x = torch.randn(2, 5, 4, requires_grad=True)

    loss = moe(x).square().mean()
    loss.backward()

    assert x.grad is not None
    assert moe.router.weight.grad is not None
    assert any(
        parameter.grad is not None
        for expert in moe.experts
        for parameter in expert.parameters()
    )
