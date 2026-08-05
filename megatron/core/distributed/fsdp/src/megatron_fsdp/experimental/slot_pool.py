# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preallocated full-buffer slots for the experimental MFSDP runtime."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from .module import FsdpModule
    from .parameter_group import FsdpParameterGroup


_SLOT_COUNT = 3
_BUFFER_ALIGNMENT = 256


class PreallocatedCommSlotPool:
    """Own three full-size byte slots shared by weights and gradients.

    Unit ``i`` in static backward order reads its full weights from slot
    ``i % 3`` and writes its full gradient/reduce-scatter input to slot
    ``(i + 2) % 3``. The unified communication stream orders ``RS(i)`` before
    ``AG(i + 2)``, so those two operations can safely use the same physical
    slot without allocator-mediated lifetime inference.
    """

    slots: tuple[torch.Tensor, ...]
    slot_nbytes: int

    def __init__(self, units: Iterable["FsdpModule"], device: torch.device) -> None:
        units = tuple(units)
        if not units:
            raise ValueError(
                "Preallocated communication slots require at least one non-root FSDP unit."
            )

        self._unit_indices = {unit: index for index, unit in enumerate(units)}
        self._unit_weight_nbytes: dict[FsdpModule, int] = {}
        self._unit_grad_nbytes: dict[FsdpModule, int] = {}
        weight_layouts: dict[FsdpModule, dict[FsdpParameterGroup, int]] = {}
        grad_layouts: dict[FsdpModule, dict[FsdpParameterGroup, int]] = {}

        max_nbytes = 0
        for unit in units:
            weight_offsets, weight_nbytes = _build_group_layout(
                unit.parameter_groups, kind="weight"
            )
            grad_offsets, grad_nbytes = _build_group_layout(
                unit.parameter_groups, kind="grad"
            )
            weight_layouts[unit] = weight_offsets
            grad_layouts[unit] = grad_offsets
            self._unit_weight_nbytes[unit] = weight_nbytes
            self._unit_grad_nbytes[unit] = grad_nbytes
            max_nbytes = max(max_nbytes, weight_nbytes, grad_nbytes)

        self.slot_nbytes = _align_up(max_nbytes)
        self.slots = tuple(
            torch.empty(self.slot_nbytes, dtype=torch.uint8, device=device)
            for _ in range(_SLOT_COUNT)
        )

        for unit in units:
            weight_slot = self.slots[self.slot_index(unit, "weight")]
            grad_slot = self.slots[self.slot_index(unit, "grad")]
            for group in unit.parameter_groups:
                weight_buffer = _typed_view(
                    weight_slot,
                    weight_layouts[unit][group],
                    group.full_buffer_numel,
                    group.dtype,
                )
                grad_buffer = None
                if group.requires_grad:
                    grad_buffer = _typed_view(
                        grad_slot,
                        grad_layouts[unit][group],
                        group.full_buffer_numel,
                        group.dtype,
                    )
                group.bind_preallocated_buffers(weight_buffer, grad_buffer)

    def slot_index(self, unit: "FsdpModule", kind: Literal["weight", "grad"]) -> int:
        """Return the physical slot assigned to a unit's full buffer."""
        index = self._unit_indices[unit]
        if kind == "weight":
            return index % _SLOT_COUNT
        if kind == "grad":
            return (index + 2) % _SLOT_COUNT
        raise ValueError(f"Unsupported slot kind: {kind!r}.")

    def unit_nbytes(self, unit: "FsdpModule", kind: Literal["weight", "grad"]) -> int:
        """Return a unit's packed logical byte size for tests and diagnostics."""
        if kind == "weight":
            return self._unit_weight_nbytes[unit]
        if kind == "grad":
            return self._unit_grad_nbytes[unit]
        raise ValueError(f"Unsupported slot kind: {kind!r}.")


def _build_group_layout(
    groups: Iterable["FsdpParameterGroup"], kind: Literal["weight", "grad"]
) -> tuple[dict["FsdpParameterGroup", int], int]:
    offsets: dict[FsdpParameterGroup, int] = {}
    offset = 0
    for group in groups:
        if kind == "grad" and not group.requires_grad:
            continue
        offset = _align_up(offset)
        offsets[group] = offset
        offset += group.full_buffer_numel * group.dtype.itemsize
    return offsets, _align_up(offset)


def _typed_view(
    slot: torch.Tensor, byte_offset: int, numel: int, dtype: torch.dtype
) -> torch.Tensor:
    nbytes = numel * dtype.itemsize
    return slot.narrow(0, byte_offset, nbytes).view(dtype)


def _align_up(nbytes: int) -> int:
    return (nbytes + _BUFFER_ALIGNMENT - 1) // _BUFFER_ALIGNMENT * _BUFFER_ALIGNMENT
