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

"""Parameter-group runtime state for the minimal Megatron-FSDP path."""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch import nn
from torch.distributed import DeviceMesh

from ..mixed_precision import MixedPrecisionPolicy
from .dbuffer import DBuffer
from .placement import Partial, Placements, Replicate, changed_mesh_axis

_CONTAINING_PARAMETER_GROUP_ATTR = "_mfsdp_parameter_group"


def get_containing_parameter_group(parameter: nn.Parameter) -> "FsdpParameterGroup | None":
    """Return the FSDP parameter group that owns ``parameter``, if any."""
    return getattr(parameter, _CONTAINING_PARAMETER_GROUP_ATTR, None)


@dataclass(frozen=True, eq=False)
class FsdpParameter:
    """One physical parameter and its FSDP runtime representations."""

    # Tied weights register one physical parameter under multiple FQNs, all relative
    # to the containing group's owning_module.
    fqns: tuple[str, ...]
    sharded: nn.Parameter
    unsharded: nn.Parameter


class FsdpParameterGroup:
    """A dtype and requires-grad homogeneous group of FSDP-owned parameters."""

    owning_module: nn.Module
    fsdp_parameters: tuple[FsdpParameter, ...]
    mesh: DeviceMesh
    dtype: torch.dtype
    requires_grad: bool
    main_weight: DBuffer
    model_weight: DBuffer
    main_grad: DBuffer | None
    _unsharded_model_weight: DBuffer
    _preallocated_partial_grad: DBuffer | None
    _uses_preallocated_unsharded_storage: bool
    _symm_mem_pool: torch.cuda.MemPool | None

    def __init__(
        self,
        owning_module: nn.Module,
        parameters: dict[str, nn.Parameter],
        mesh: DeviceMesh,
        placements: Placements,
        mixed_precision_policy: MixedPrecisionPolicy,
        use_symm_mem: bool = False,
    ) -> None:
        """Create persistent sharded buffers for a group of parameters.

        Args:
            owning_module: Closest FSDP root module that owns this parameter group.
            parameters: Root-module-relative FQNs and their parameters.
            mesh: Device mesh used for all DBuffer storage in this version.
            placements: Parameter, gradient, and optimizer placements.
            mixed_precision_policy: Precision policy for main weights and gradients.
            use_symm_mem: Allocate communication staging buffers from PyTorch's
                NCCL symmetric-memory pool.
        """
        if not parameters:
            raise ValueError("FsdpParameterGroup requires at least one parameter.")

        parameter_to_fqns: dict[nn.Parameter, list[str]] = {}
        for fqn, parameter in parameters.items():
            parameter_to_fqns.setdefault(parameter, []).append(fqn)

        model_weight_placements = tuple(placements.parameter)
        main_grad_placements = tuple(placements.gradient)
        main_weight_placements = tuple(placements.optimizer)

        # Python dicts preserve insertion order, so parameter_to_fqns and
        # fsdp_parameters define the same stable DBuffer tensor order.
        self.owning_module = owning_module
        self.mesh = mesh
        first_parameter = next(iter(parameter_to_fqns))
        self.dtype = first_parameter.dtype
        self.requires_grad = first_parameter.requires_grad
        for parameter, fqns in parameter_to_fqns.items():
            if parameter.dtype != self.dtype:
                raise ValueError(
                    f"Expected parameter {fqns!r} to have dtype {self.dtype}, "
                    f"got {parameter.dtype}."
                )
            if parameter.requires_grad != self.requires_grad:
                raise ValueError(
                    f"Expected parameter {fqns!r} to have requires_grad={self.requires_grad}, "
                    f"got {parameter.requires_grad}."
                )

        tensor_shapes = tuple(parameter.shape for parameter in parameter_to_fqns)
        main_weight_dtype = mixed_precision_policy.main_params_dtype or torch.float32
        self.main_weight = DBuffer.distribute_tensors(
            (parameter.to(dtype=main_weight_dtype) for parameter in parameter_to_fqns),
            mesh=self.mesh,
            placements=main_weight_placements,
        )

        if use_symm_mem:
            # PyTorch caches this in C++ and returns early when the backend is already NCCL.
            symm_mem.set_backend("NCCL")
            self._symm_mem_pool = symm_mem.get_mem_pool(self.main_weight.device)
        else:
            self._symm_mem_pool = None

        with self._symmetric_memory_context():
            self._unsharded_model_weight = DBuffer(
                mesh=self.mesh,
                placements=[Replicate()] * self.mesh.ndim,
                tensor_shapes=tensor_shapes,
                dtype=self.dtype,
                device=self.main_weight.device,
            )
        if main_weight_dtype == self.dtype and main_weight_placements == model_weight_placements:
            self.model_weight = self.main_weight
        else:
            self.model_weight = DBuffer(
                mesh=self.mesh,
                placements=model_weight_placements,
                tensor_shapes=tensor_shapes,
                dtype=self.dtype,
                device=self.main_weight.device,
            )

        self.main_grad = None
        self._preallocated_partial_grad = None
        self._uses_preallocated_unsharded_storage = False
        if self.requires_grad:
            grad_dtype = mixed_precision_policy.main_grads_dtype or self.dtype
            # Keep main_grad persistent for the initial implementation. For micro-batch
            # size 1, this allocation could be delayed until post_backward and then
            # eagerly deallocated right after optimizer.step(), avoiding main_grad
            # storage during forward. That requires a separate lifetime contract with
            # the optimizer, so this version keeps the simpler persistent buffer.
            self.main_grad = DBuffer(
                mesh=self.mesh,
                placements=main_grad_placements,
                tensor_shapes=self.main_weight.layout.tensor_shapes,
                dtype=grad_dtype,
                device=self.main_weight.device,
            )
            assert self.main_grad.layout == self.main_weight.layout, (
                "main_grad is built from main_weight tensor shapes on the same mesh, "
                "and DBuffer layouts are deterministic from those shapes and mesh size."
            )
            # main_grad rests here (DP-outer-Partial for HSDP) between microbatches and
            # is finalized to main_weight's placements after the last microbatch.
            self._accumulation_placements = main_grad_placements
        fsdp_parameters: list[FsdpParameter] = []
        main_grad_dtype = self.main_grad.dtype if self.main_grad is not None else None
        for index, (parameter, fqns) in enumerate(parameter_to_fqns.items()):
            unsharded_tensor = self._unsharded_model_weight.get_local_tensor(index)
            if parameter.is_meta:
                # A meta Parameter cannot set .data to a real tensor because their
                # TensorImpl types are incompatible, so swap in a materialized Parameter.
                # This may be problematic if attributes from the original Parameter need
                # to be copied to the unsharded Parameter.
                materialized_parameter = nn.Parameter(
                    unsharded_tensor, requires_grad=parameter.requires_grad
                )
                torch.utils.swap_tensors(parameter, materialized_parameter)
            else:
                parameter.data = unsharded_tensor
                parameter.grad = None
            setattr(parameter, _CONTAINING_PARAMETER_GROUP_ATTR, self)

            sharded_parameter = nn.Parameter(
                self.main_weight.get_dtensor(index), requires_grad=parameter.requires_grad
            )
            if main_grad_dtype:
                sharded_parameter.grad_dtype = main_grad_dtype
            setattr(sharded_parameter, _CONTAINING_PARAMETER_GROUP_ATTR, self)
            fsdp_parameters.append(
                FsdpParameter(fqns=tuple(fqns), sharded=sharded_parameter, unsharded=parameter)
            )
        self.fsdp_parameters = tuple(fsdp_parameters)

        # Compute weights must be initialized before the first forward; subsequent
        # refreshes happen from the FSDP optimizer's post-step hook.
        self.sync_model_weight_from_main_weight()
        self._switch_to_sharded_parameters()
        self._unsharded_model_weight.release_storage()

    def _symmetric_memory_context(self):
        if self._symm_mem_pool is None:
            return nullcontext()
        return torch.cuda.use_mem_pool(self._symm_mem_pool)

    def _set_module_parameter(self, fqns: tuple[str, ...], parameter: nn.Parameter) -> None:
        for fqn in fqns:
            module, parameter_name = _get_parameter_owner(self.owning_module, fqn)
            module._parameters[parameter_name] = parameter

    def _switch_to_sharded_parameters(self) -> None:
        for fsdp_parameter in self.fsdp_parameters:
            self._set_module_parameter(fsdp_parameter.fqns, fsdp_parameter.sharded)

    def _switch_to_unsharded_parameters(self) -> None:
        for fsdp_parameter in self.fsdp_parameters:
            self._set_module_parameter(fsdp_parameter.fqns, fsdp_parameter.unsharded)

    def sync_model_weight_from_main_weight(self) -> None:
        """Refresh compute weights from optimizer weights."""
        if self.main_weight is self.model_weight:
            return

        if self.main_weight.placements == self.model_weight.placements:
            self.main_weight.cast(self.model_weight.dtype, out=self.model_weight)
            return

        # main_weight is typically the higher-precision optimizer dtype, while
        # model_weight is the lower-precision compute dtype. Cast before redistributing
        # so cross-rank communication moves the smaller compute-dtype payload.
        self.main_weight.cast(self.model_weight.dtype).redistribute(
            self.model_weight.placements, out=self.model_weight
        )

    def unshard_parameters(self) -> None:
        """Install full parameters for local compute."""
        if not self._uses_preallocated_unsharded_storage:
            with self._symmetric_memory_context():
                self._unsharded_model_weight.reallocate_storage()
        # This buffer backs unsharded Parameters whose views may be saved by autograd.
        # Autograd records a tensor's version counter when saving it for backward, and
        # in-place writes like the out= redistribution below increment that counter even
        # under no_grad. Without preserving it, backward can fail with "modified by an
        # inplace operation" even though FSDP only materialized internal storage.
        gather_axis = changed_mesh_axis(
            self.model_weight.placements, self._unsharded_model_weight.placements
        )
        if gather_axis is None:
            raise RuntimeError("FSDP parameter unshard requires a changed placement axis.")
        with torch.autograd._unsafe_preserve_version_counter(
            self._unsharded_model_weight.local_buffer
        ):
            if self._symm_mem_pool is not None:
                self._unsharded_model_weight.rendezvous(gather_axis)
            self.model_weight.redistribute(
                self._unsharded_model_weight.placements, out=self._unsharded_model_weight
            )
        self._switch_to_unsharded_parameters()

    def reshard_parameters(self) -> None:
        """Install sharded DTensor parameters on the owning modules."""
        self._switch_to_sharded_parameters()

    def release_unsharded_storage(self) -> None:
        """Release this group's full-parameter storage."""
        # This method is shared by the post-forward and post-backward release
        # paths. Post-forward must release storage because autograd may have
        # saved forward views into the unsharded parameters. Post-backward could
        # replace unsharded parameter .data with size-0 empty tensors, instead
        # of releasing storage, because autograd has consumed those saved views.
        # That alternative is not much cleaner, and splitting post-forward and
        # post-backward reshard behavior would make the caller code less clean,
        # so keep the shared storage-release path.
        if not self._uses_preallocated_unsharded_storage:
            self._unsharded_model_weight.release_storage()

    @property
    def full_buffer_numel(self) -> int:
        """Return the logical element count of a replicated full buffer."""
        return self._unsharded_model_weight.local_buffer.numel()

    @property
    def preallocated_partial_grad(self) -> DBuffer | None:
        """Return this group's preallocated reduce-scatter input, if enabled."""
        return self._preallocated_partial_grad

    def bind_preallocated_buffers(
        self, weight_buffer: torch.Tensor, grad_buffer: torch.Tensor | None
    ) -> None:
        """Bind full weight and gradient storage to persistent slot views."""
        if self._symm_mem_pool is not None:
            raise ValueError("Preallocated communication slots do not support symmetric memory.")
        if self._uses_preallocated_unsharded_storage:
            raise RuntimeError("This FSDP parameter group is already bound to a slot pool.")
        if weight_buffer.dtype != self.dtype or weight_buffer.numel() != self.full_buffer_numel:
            raise ValueError("Preallocated weight buffer does not match the parameter group.")
        if self.requires_grad:
            if (
                grad_buffer is None
                or grad_buffer.dtype != self.dtype
                or grad_buffer.numel() != self.full_buffer_numel
            ):
                raise ValueError("Preallocated gradient buffer does not match the parameter group.")
        elif grad_buffer is not None:
            raise ValueError("A frozen parameter group must not receive a gradient buffer.")

        self._unsharded_model_weight.local_buffer = weight_buffer
        self._uses_preallocated_unsharded_storage = True
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            fsdp_parameter.unsharded.data = self._unsharded_model_weight.get_local_tensor(index)
            fsdp_parameter.unsharded.grad = None

        if grad_buffer is not None:
            self._preallocated_partial_grad = DBuffer.from_local(
                grad_buffer,
                mesh=self.mesh,
                placements=[Partial(dist.ReduceOp.AVG)] * self.mesh.ndim,
                tensor_shapes=self._unsharded_model_weight.layout.tensor_shapes,
            )

    def prepare_preallocated_gradients(self) -> None:
        """Zero and install slot-backed full gradient views before backward compute."""
        partial_grad = self._preallocated_partial_grad
        if partial_grad is None:
            raise RuntimeError("This parameter group has no preallocated gradient buffer.")
        partial_grad.local_buffer.zero_()
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            if fsdp_parameter.unsharded.grad is not None:
                raise RuntimeError(
                    f"Unexpected existing gradient for FSDP parameter {fsdp_parameter.fqns!r}."
                )
            fsdp_parameter.unsharded.grad = partial_grad.get_local_tensor(index)

    def take_preallocated_partial_grad(self) -> DBuffer:
        """Detach validated slot-backed parameter grads for reduce-scatter."""
        partial_grad = self._preallocated_partial_grad
        if partial_grad is None:
            raise RuntimeError("This parameter group has no preallocated gradient buffer.")
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            expected_grad = partial_grad.get_local_tensor(index)
            actual_grad = fsdp_parameter.unsharded.grad
            if actual_grad is None:
                raise RuntimeError(f"Missing gradient for FSDP parameter {fsdp_parameter.fqns!r}.")
            if (
                actual_grad.data_ptr() != expected_grad.data_ptr()
                or actual_grad.shape != expected_grad.shape
                or actual_grad.stride() != expected_grad.stride()
            ):
                raise RuntimeError(
                    "Autograd replaced an FSDP parameter's preallocated gradient view; "
                    "the preallocated communication-slot path requires in-place accumulation."
                )
            fsdp_parameter.unsharded.grad = None
        return partial_grad

    def allocate_partial_grad_buffer(self, allow_missing_gradients: bool = False) -> DBuffer:
        """Allocate the unreduced reduce-scatter input buffer.

        Args:
            allow_missing_gradients: Whether parameters without a local gradient
                may contribute zero to the collective. Root-owned parameters use
                this at the optimizer boundary so every rank reduces the same
                fixed parameter groups even when their active branches differ.
        """
        assert self.main_grad is not None

        # NCCL symmetric-memory reduce-scatter only selects the symmetric kernel for SUM today.
        # Preserve AVG semantics by reducing SUM and scaling the output below.
        partial_op = dist.ReduceOp.AVG if self._symm_mem_pool is None else dist.ReduceOp.SUM
        first_grad: torch.Tensor | None = None
        for fsdp_parameter in self.fsdp_parameters:
            grad = fsdp_parameter.unsharded.grad
            if grad is None and not allow_missing_gradients:
                raise RuntimeError(f"Missing gradient for FSDP parameter {fsdp_parameter.fqns!r}.")
            if grad is not None and first_grad is None:
                first_grad = grad

        dtype = first_grad.dtype if first_grad is not None else self.dtype
        device = first_grad.device if first_grad is not None else self.main_weight.device
        with self._symmetric_memory_context():
            return DBuffer(
                mesh=self.mesh,
                placements=[Partial(partial_op)] * self.mesh.ndim,
                tensor_shapes=self.main_weight.layout.tensor_shapes,
                dtype=dtype,
                device=device,
            )

    def copy_gradients_to_partial_buffer(
        self, partial_grad: DBuffer, allow_missing_gradients: bool = False
    ) -> None:
        """Pack full local gradients into an existing reduce-scatter input buffer."""
        # A future fused-wgrad path can write directly into these buffer views.
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            grad = fsdp_parameter.unsharded.grad
            partial_tensor = partial_grad.get_local_tensor(index)
            if grad is None:
                if not allow_missing_gradients:
                    raise RuntimeError(
                        f"Missing gradient for FSDP parameter {fsdp_parameter.fqns!r}."
                    )
                partial_tensor.zero_()
                continue
            partial_tensor.copy_(grad)
            fsdp_parameter.unsharded.grad = None

    def _has_sharded_grads(self) -> bool:
        has_any_grad = False
        has_any_missing_grad = False
        for fsdp_parameter in self.fsdp_parameters:
            if fsdp_parameter.sharded.grad is None:
                has_any_missing_grad = True
            else:
                has_any_grad = True
        if has_any_grad and has_any_missing_grad:
            raise RuntimeError("FSDP sharded gradients must be either all set or all None.")
        return has_any_grad

    def reduce_partial_gradients(
        self, partial_grad: DBuffer, is_last_microbatch: bool = True
    ) -> None:
        """Reduce a packed partial gradient buffer into sharded parameter gradients.

        For HSDP main_grad rests DP-outer-Partial (Partial where main_weight is
        Replicate) between microbatches, accumulating each backward through the
        standard zero_grad contract; the last microbatch reduces the DP-outer axes,
        finalizing main_grad to main_weight's placements so ``.grad`` is the fully
        reduced gradient before ``optimizer.step()``. With every axis Flat (plain
        DP) main_grad already rests finalized.
        """
        assert self.main_grad is not None

        # zero_grad(set_to_none=True) clears sharded parameter grads, so this
        # backward can reduce directly into main_grad. zero_grad(set_to_none=False)
        # leaves sharded grads installed, so this backward accumulates into main_grad.
        has_sharded_grads = self._has_sharded_grads()

        # A non-accumulation main_grad means the previous step finalized it; this
        # only happens on the first microbatch. Redistribute it back to the
        # DP-outer-Partial accumulation placement -- a metadata relabel for HSDP,
        # and a fresh reduce-scattered buffer for HFSDP in the future.
        if self.main_grad.placements != self._accumulation_placements:
            self.main_grad = self.main_grad.redistribute(self._accumulation_placements)

        can_reduce_into_main_grad = (
            not has_sharded_grads and partial_grad.dtype == self.main_grad.dtype
        )
        reduce_axis = changed_mesh_axis(partial_grad.placements, self.main_grad.placements)
        if reduce_axis is None:
            raise RuntimeError("FSDP gradient reduction requires a changed placement axis.")
        partial_reduce_op = partial_grad.placements[reduce_axis].reduce_op
        grad_divisor = self.mesh.size(reduce_axis) if partial_reduce_op == dist.ReduceOp.SUM else 1
        if self._symm_mem_pool is not None:
            partial_grad.rendezvous(reduce_axis)
        if can_reduce_into_main_grad:
            partial_grad.redistribute(self.main_grad.placements, out=self.main_grad)
            if grad_divisor != 1:
                self.main_grad.local_buffer.div_(grad_divisor)
        else:
            reduced_grad = partial_grad.redistribute(self.main_grad.placements)
            if grad_divisor != 1:
                reduced_grad.local_buffer.div_(grad_divisor)
            if has_sharded_grads:
                self.main_grad.local_buffer.add_(reduced_grad.local_buffer)
            else:
                self.main_grad.local_buffer.copy_(reduced_grad.local_buffer)

        if is_last_microbatch:
            # Finalize the deferred DP-outer reduction (all-reduce for HSDP,
            # reduce-scatter for HFSDP) before binding the sharded parameter grads.
            self.main_grad = self.main_grad.redistribute(self.main_weight.placements)

        # Make each sharded parameter's .grad consistent with the final main_grad.
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            fsdp_parameter.sharded.grad = self.main_grad.get_dtensor(index)


def _get_parameter_owner(module: nn.Module, name: str) -> tuple[nn.Module, str]:
    """Resolve a root-module-relative parameter FQN to its direct owner."""
    module_name, separator, parameter_name = name.rpartition(".")
    owner = module.get_submodule(module_name) if separator else module
    return owner, parameter_name
