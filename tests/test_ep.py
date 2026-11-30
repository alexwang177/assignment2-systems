"""Starter contracts for expert parallelism."""

import pytest
import torch

from cs336_systems.expert_parallel import (
    DispatchResult,
    ExpertParallelMoE,
    combine_expert_outputs,
    dispatch_tokens,
)


def test_expert_parallel_constructor_stores_configuration():
    moe = ExpertParallelMoE(num_experts=4, hidden_size=8, expert_size=16, top_k=2)

    assert moe.num_experts == 4
    assert moe.hidden_size == 8
    assert moe.expert_size == 16
    assert moe.top_k == 2
    assert moe.group is None


def test_expert_parallel_constructor_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        ExpertParallelMoE(num_experts=4, hidden_size=8, expert_size=16, top_k=0)
    with pytest.raises(ValueError):
        ExpertParallelMoE(num_experts=4, hidden_size=8, expert_size=16, top_k=5)


def test_dispatch_result_documents_reverse_dispatch_metadata():
    fields = set(DispatchResult.__dataclass_fields__)

    assert {
        "tokens",
        "local_expert_indices",
        "routing_weights",
        "source_token_indices",
        "source_ranks",
        "input_splits",
        "output_splits",
        "original_shape",
    } <= fields


def test_expert_parallel_interfaces_are_unimplemented():
    moe = ExpertParallelMoE(num_experts=4, hidden_size=8, expert_size=16)
    x = torch.randn(4, 8)
    indices = torch.zeros(4, 1, dtype=torch.long)
    weights = torch.ones(4, 1)

    with pytest.raises(NotImplementedError):
        moe(x)
    with pytest.raises(NotImplementedError):
        dispatch_tokens(x, indices, weights, num_experts=4)
    with pytest.raises(NotImplementedError):
        combine_expert_outputs(x, dispatch=None)
