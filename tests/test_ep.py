"""End-to-end tests for expert parallelism."""

import torch
import torch.multiprocessing as mp

from cs336_systems.basic_moe import BasicMoE
from cs336_systems.expert_parallel import DispatchResult, ExpertParallelMoE
from tests.common import _cleanup_process_group, _setup_process_group


WORLD_SIZE = 2


def test_dispatch_result_contains_reverse_dispatch_metadata():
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


def _expert_parallel_forward_worker(rank: int, world_size: int):
    device = _setup_process_group(rank, world_size, backend="gloo")
    try:
        torch.manual_seed(123)

        num_experts, hidden_size, expert_size = 4, 4, 8
        reference = BasicMoE(
            num_experts=num_experts,
            hidden_size=hidden_size,
            expert_size=expert_size,
            top_k=1,
        ).to(device)
        distributed = ExpertParallelMoE(
            num_experts=num_experts,
            hidden_size=hidden_size,
            expert_size=expert_size,
            top_k=1,
        ).to(device)

        # Give the distributed model the same router and expert parameters as
        # the local reference. Each rank receives only its owned expert shards.
        with torch.no_grad():
            distributed.router.weight.copy_(reference.router.weight)
            for local_expert_id, local_expert in enumerate(distributed.local_experts):
                global_expert_id = rank * distributed.experts_per_rank + local_expert_id
                local_expert.load_state_dict(reference.experts[global_expert_id].state_dict())

        x_reference = torch.randn(2, 3, hidden_size, device=device, requires_grad=True)
        x_distributed = x_reference.detach().clone().requires_grad_()
        expected = reference(x_reference)
        actual = distributed(x_distributed)

        assert actual.shape == expected.shape
        assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)

        grad_output = torch.randn_like(expected)
        (expected * grad_output).sum().backward()
        (actual * grad_output).sum().backward()

        assert x_distributed.grad is not None
        assert torch.allclose(x_distributed.grad, x_reference.grad, atol=1e-5, rtol=1e-5)
        assert distributed.router.weight.grad is not None
        assert torch.allclose(
            distributed.router.weight.grad,
            reference.router.weight.grad,
            atol=1e-5,
            rtol=1e-5,
        )

        for local_expert_id, local_expert in enumerate(distributed.local_experts):
            global_expert_id = rank * distributed.experts_per_rank + local_expert_id
            for distributed_parameter, reference_parameter in zip(
                local_expert.parameters(),
                reference.experts[global_expert_id].parameters(),
            ):
                assert distributed_parameter.grad is not None
                # Every rank uses the same input in this test, so each
                # expert receives the reference batch once per rank.
                expected_gradient = WORLD_SIZE * reference_parameter.grad
                assert torch.allclose(
                    distributed_parameter.grad,
                    expected_gradient,
                    atol=1e-5,
                    rtol=1e-5,
                )
    finally:
        _cleanup_process_group()


def test_expert_parallel_forward_matches_local_reference():
    mp.spawn(
        _expert_parallel_forward_worker,
        args=(WORLD_SIZE,),
        nprocs=WORLD_SIZE,
        join=True,
    )
