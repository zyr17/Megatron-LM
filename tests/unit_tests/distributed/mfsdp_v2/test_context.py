# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for experimental Megatron-FSDP runtime contexts."""

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    Flat,
    Placements,
    fully_shard,
)


class NestedModel(nn.Module):
    """Model with direct and child-owned parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(4))
        self.inner = nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the nested model."""
        return self.inner(x) + self.bias


class MultiChildModel(nn.Module):
    """Model with direct parameters and multiple child FsdpModules."""

    def __init__(self, dim: int, num_children: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(dim))
        self.layers = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_children)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run through every child layer with a root-owned bias."""
        x = x + self.bias
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


class BranchModel(nn.Module):
    """Nested branch with its own child FsdpModule."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(dim))
        self.inner = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the nested branch."""
        return torch.relu(self.inner(x) + self.bias)


class NestedSiblingModel(nn.Module):
    """Model with a nested left subtree and a right sibling."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(dim))
        self.left = BranchModel(dim)
        self.right = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the nested subtree before the right sibling."""
        return self.right(self.left(x) + self.bias)


class MixedDtypeUnit(nn.Module):
    """Fixed-shape unit with variable payload and two parameter dtype groups."""

    def __init__(self, dim: int, padding_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim, dtype=torch.bfloat16))
        self.padding = nn.Parameter(torch.zeros(padding_size, dtype=torch.bfloat16))
        self.scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Use every parameter while preserving the input/output shape."""
        output = torch.nn.functional.linear(x, self.weight)
        return output * self.scale.to(output.dtype) + self.padding.sum() * 0


def _flat_placements() -> Placements:
    return Placements(dp_axes=[0], parameter=[Flat()], gradient=[Flat()], optimizer=[Flat()])


def test_child_then_parent_share_one_context(distributed_setup):
    """A parent FsdpModule should lazily create one context for its subtree."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = NestedModel().to(device)

    fully_shard(model.inner, mesh=mesh, placements=_flat_placements())
    fully_shard(model, mesh=mesh, placements=_flat_placements())

    with torch.no_grad():
        model(torch.ones(2, 4, device=device))

    assert model.inner.context is model.context
    assert model.is_root()
    assert not model.inner.is_root()


def test_two_child_subtrees_then_parent_collapse_to_one_context(distributed_setup):
    """Sharding a parent should lazily assign one context across child subtrees."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=4, num_children=2).to(device)

    fully_shard(model.layers[0], mesh=mesh, placements=_flat_placements())
    fully_shard(model.layers[1], mesh=mesh, placements=_flat_placements())
    fully_shard(model, mesh=mesh, placements=_flat_placements())

    with torch.no_grad():
        model(torch.ones(2, 4, device=device))

    assert model.layers[0].context is model.context
    assert model.layers[1].context is model.context


def test_sibling_roots_without_parent_keep_separate_contexts(distributed_setup):
    """Independent FSDP roots should not share runtime scheduling state."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=4, num_children=2).to(device)

    fully_shard(model.layers[0], mesh=mesh, placements=_flat_placements())
    fully_shard(model.layers[1], mesh=mesh, placements=_flat_placements())

    with torch.no_grad():
        model(torch.ones(2, 4, device=device))

    assert model.layers[0].context is not model.layers[1].context
    assert model.layers[0].is_root()
    assert model.layers[1].is_root()


def test_nested_prefetch_orders_use_dfs(distributed_setup):
    """Nested FsdpModules should use DFS orders for one-step prefetch."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = NestedSiblingModel(dim=4).to(device)

    fully_shard(model.left.inner, mesh=mesh, placements=_flat_placements())
    fully_shard(model.left, mesh=mesh, placements=_flat_placements())
    fully_shard(model.right, mesh=mesh, placements=_flat_placements())
    fully_shard(model, mesh=mesh, placements=_flat_placements())

    with torch.no_grad():
        model(torch.ones(2, 4, device=device))

    context = model.context
    assert list(context.forward_order) == [model.left, model.left.inner, model.right]
    assert list(context.backward_order) == [model.right, model.left, model.left.inner]


def test_unified_comm_schedule_shares_stream_and_builds_depth_two_window(distributed_setup):
    """The unified schedule should use one stream and retain two backward units."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=4, num_children=4).to(device)

    for layer in model.layers:
        fully_shard(layer, mesh=mesh, placements=_flat_placements(), use_unified_comm_schedule=True)
    fully_shard(model, mesh=mesh, placements=_flat_placements(), use_unified_comm_schedule=True)

    with torch.no_grad():
        model(torch.ones(2, 4, device=device))

    context = model.context
    assert context.allgather_stream is context.reduce_scatter_stream
    assert context.preallocated_slot_pool is None
    assert list(context.backward_unit_order) == list(reversed(model.layers))
    assert context.retained_backward_units == frozenset((model.layers[3], model.layers[2]))


def test_unified_comm_schedule_must_match_across_subtree(distributed_setup):
    """Mixed schedule settings in one FSDP subtree should fail during lazy init."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=4, num_children=1).to(device)
    fully_shard(
        model.layers[0], mesh=mesh, placements=_flat_placements(), use_unified_comm_schedule=True
    )
    fully_shard(model, mesh=mesh, placements=_flat_placements())

    with pytest.raises(ValueError, match="Every fully_shard call"):
        model(torch.ones(2, 4, device=device))


def test_preallocated_comm_slots_require_unified_schedule(distributed_setup):
    """The slot pool is meaningful only with the RS-before-AG unified schedule."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Linear(4, 4, bias=False, device=device)

    with pytest.raises(ValueError, match="requires use_unified_comm_schedule=True"):
        fully_shard(
            model,
            mesh=mesh,
            placements=_flat_placements(),
            use_preallocated_comm_slots=True,
        )


def test_preallocated_comm_slots_must_match_across_subtree(distributed_setup):
    """Every unit must agree on whether buffers are bound to the shared slot pool."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=4, num_children=1).to(device)
    fully_shard(
        model.layers[0],
        mesh=mesh,
        placements=_flat_placements(),
        use_unified_comm_schedule=True,
        use_preallocated_comm_slots=True,
    )
    fully_shard(
        model,
        mesh=mesh,
        placements=_flat_placements(),
        use_unified_comm_schedule=True,
    )

    with pytest.raises(ValueError, match="use_preallocated_comm_slots value"):
        model(torch.ones(2, 4, device=device))


def test_preallocated_comm_slots_use_max_packed_unit_size(distributed_setup):
    """Three equally sized slots should fit the largest multi-dtype FSDP unit."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Sequential(
        *[MixedDtypeUnit(dim=16, padding_size=size) for size in (1, 17, 65, 129)]
    ).to(device)
    for layer in model:
        fully_shard(
            layer,
            mesh=mesh,
            placements=_flat_placements(),
            use_unified_comm_schedule=True,
            use_preallocated_comm_slots=True,
        )
    fully_shard(
        model,
        mesh=mesh,
        placements=_flat_placements(),
        use_unified_comm_schedule=True,
        use_preallocated_comm_slots=True,
    )

    with torch.no_grad():
        model(torch.randn(2, 16, dtype=torch.bfloat16, device=device))

    pool = model.context.preallocated_slot_pool
    assert pool is not None
    expected_max_nbytes = 0
    for layer in model:
        offset = 0
        for group in layer.parameter_groups:
            offset = (offset + 255) // 256 * 256
            offset += group.full_buffer_numel * group.dtype.itemsize
        expected_max_nbytes = max(expected_max_nbytes, (offset + 255) // 256 * 256)
    assert pool.slot_nbytes == expected_max_nbytes

    for index, layer in enumerate(reversed(model)):
        for group in layer.parameter_groups:
            partial_grad = group.preallocated_partial_grad
            assert partial_grad is not None
            assert (
                group._unsharded_model_weight.local_buffer.untyped_storage().data_ptr()
                == pool.slots[index % 3].untyped_storage().data_ptr()
            )
            assert (
                partial_grad.local_buffer.untyped_storage().data_ptr()
                == pool.slots[(index + 2) % 3].untyped_storage().data_ptr()
            )
