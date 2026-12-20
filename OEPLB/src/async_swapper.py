from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import socket
import time
from typing import NamedTuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def final_slot_sources(plan):
    """Map each changed (layer, destination slot) to its ORIGINAL source slot."""
    sources = {}
    for op in plan:
        layer, a, b = op.layer_id, op.phys_slot_a, op.phys_slot_b
        sources[layer, a], sources[layer, b] = (
            sources.get((layer, b), b), sources.get((layer, a), a)
        )
    return {key: source for key, source in sources.items() if key[1] != source}


class _CudaIpcMemHandle(ctypes.Structure):
    # cudaIpcMemHandle_t is 64 opaque bytes in NVIDIA's CUDA runtime ABI.
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


class _IpcRuntime:
    """Bind the engine's libcudart. Export only dedicated cudaMalloc buffers."""

    def __init__(self, runtime_factory=None):
        if runtime_factory is None:
            from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

            runtime_factory = CudaRTLibrary
        self.runtime = runtime_factory()
        # Bind the NVIDIA ABI locally. Cross-platform wrappers may declare
        # a different size for the by-value IPC handle.
        lib = self.runtime.lib
        ptr = ctypes.c_void_p
        self.get_handle = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.POINTER(_CudaIpcMemHandle), ptr
        )(("cudaIpcGetMemHandle", lib))
        self.open_handle = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.POINTER(ptr), _CudaIpcMemHandle, ctypes.c_uint
        )(("cudaIpcOpenMemHandle", lib))
        self.close_handle = ctypes.CFUNCTYPE(ctypes.c_int, ptr)(
            ("cudaIpcCloseMemHandle", lib)
        )
        self.copy_async = ctypes.CFUNCTYPE(
            ctypes.c_int, ptr, ptr, ctypes.c_size_t, ctypes.c_int, ptr
        )(("cudaMemcpyAsync", lib))
        self.get_bus_id = ctypes.CFUNCTYPE(
            ctypes.c_int, ptr, ctypes.c_int, ctypes.c_int
        )(("cudaDeviceGetPCIBusId", lib))

    def bus_id(self, device):
        result = ctypes.create_string_buffer(32)
        self.runtime.CUDART_CHECK(self.get_bus_id(result, len(result), device))
        return result.value

    def export(self, pointer):
        handle = _CudaIpcMemHandle()
        self.runtime.CUDART_CHECK(self.get_handle(ctypes.byref(handle), pointer))
        return bytes(handle)

    def open(self, handle):
        pointer = ctypes.c_void_p()
        # cudaIpcMemLazyEnablePeerAccess permits opening the remote GPU allocation.
        self.runtime.CUDART_CHECK(self.open_handle(
            ctypes.byref(pointer), _CudaIpcMemHandle.from_buffer_copy(handle), 1
        ))
        return pointer.value

    def copy(self, destination, source, size, stream):
        if size:
            # cudaMemcpyDefault infers D2D from the unified virtual addresses.
            self.runtime.CUDART_CHECK(self.copy_async(destination, source, size, 4, stream.cuda_stream))

    def close(self, pointer):
        self.runtime.CUDART_CHECK(self.close_handle(pointer))


class _CudaByteArray:
    """Non-owning PyTorch view of a local cudaMalloc staging allocation."""

    def __init__(self, pointer, size):
        self.__cuda_array_interface__ = {
            "version": 2, "shape": (size,), "typestr": "|u1", "data": (pointer, False),
        }


class _Send(NamedTuple):
    tensor: torch.Tensor
    peer: int
    offset: int
    pack_offset: int | None


class _StagedPlan(NamedTuple):
    plan: list
    pointer: ctypes.c_void_p | None
    peers: dict
    buffer: torch.Tensor | None
    receives: list
    # Raw CUDA copies bypass the PyTorch allocator. Keep source tensors alive
    # on every rank until its transfer stream has completed.
    sends: list
    done: torch.cuda.Event | None
    stage_error: str | None
    expected_hashes: dict | None


def _tensor_digest(tensor):
    # Compare the actual payload, including packed FP8 and non-contiguous scales.
    payload = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    return hashlib.sha256(payload.numpy()).digest()


def _aligned(offset):
    return (offset + 15) // 16 * 16


class _IpcMigration:
    """Send into private staging over CUDA IPC. Gloo only exchanges CPU metadata."""

    def __init__(self, my_rank, num_local, cap, *, cpu_group=None, runtime_factory=None):
        if cpu_group is None:
            from sglang.srt.distributed.parallel_state import get_moe_ep_group

            cpu_group = get_moe_ep_group().cpu_group
        self.group = cpu_group
        self.size = dist.get_world_size(self.group)
        self.rank = my_rank
        self.num_local = num_local
        self.cap = cap
        self.verify_bytes = os.getenv("AERO_VERIFY_MIGRATION_BYTES") == "1"
        if self.size != dist.get_world_size() or dist.get_backend(self.group) != "gloo":
            raise ValueError("CUDA IPC migration requires the entire EP world and a Gloo CPU group")
        # Ordinals may be private to a process. PCI bus IDs identify devices on a host.
        error, bus_id = None, None
        try:
            if not torch.version.cuda:
                raise RuntimeError("CUDA IPC migration requires NVIDIA CUDA")
            self.device = torch.cuda.current_device()
            self.cuda = _IpcRuntime(runtime_factory)
            bus_id = self.cuda.bus_id(self.device)
            self.stream = torch.cuda.Stream(device=self.device)
        except Exception as exc:
            error = str(exc)
        topology = self.gather((error, socket.gethostname(), bus_id, my_rank, cap, num_local,
                                self.verify_bytes))
        errors, hosts, devices, ranks, caps, capacities, audits = zip(*topology)
        if any(msg is not None for msg in errors):
            raise RuntimeError(f"CUDA IPC migration initialization failed: {errors}")
        if (len(set(hosts)) != 1 or len(set(devices)) != self.size
                or list(ranks) != list(range(self.size)) or len(set(caps)) != 1
                or len(set(capacities)) != 1 or len(set(audits)) != 1 or cap <= 0):
            raise ValueError("CUDA IPC migration needs one EP rank per GPU on a single host, "
                             "matching rank order, and the same positive staging limit")

    def gather(self, local):
        result = [None] * self.size
        dist.all_gather_object(result, local, group=self.group)
        return result

    def describe(self, plan, routed_weights):
        """Derive identical wire layouts. Transposed scales are packed on the sender."""
        moves = final_slot_sources(plan)
        layers = sorted({layer for layer, slot in moves})
        schema = []
        for layer in layers:
            weights = routed_weights[layer]
            if not weights or any(
                not w.is_cuda or w.device.index != self.device or w.layout != torch.strided
                or w.ndim < 1 or w.shape[0] != self.num_local for w in weights
            ):
                raise ValueError(f"Unsupported expert tensor layout in layer {layer}")
            schema.append([(str(w.dtype), tuple(w.shape)) for w in weights])

        offsets = [0] * self.size
        sends, receives = [], []
        for (layer, dst), src in sorted(moves.items()):
            src_rank, src_slot = divmod(src, self.num_local)
            dst_rank, dst_slot = divmod(dst, self.num_local)
            if min(src, dst) < 0 or max(src_rank, dst_rank) >= self.size:
                raise ValueError(f"Expert placement references invalid slots {src} and {dst}")
            for weight in routed_weights[layer]:
                if weight.numel() == 0:
                    continue
                offset = _aligned(offsets[dst_rank])
                offsets[dst_rank] = offset + weight[0].numel() * weight.element_size()
                if self.rank == src_rank:
                    sends.append(_Send(weight[src_slot], dst_rank, offset, None))
                if self.rank == dst_rank:
                    receives.append((weight[dst_slot], offset))

        size = offsets[self.rank]
        for i, send in enumerate(sends):
            if not send.tensor.is_contiguous():
                size = _aligned(size)
                sends[i] = send._replace(pack_offset=size)
                size += send.tensor.numel() * send.tensor.element_size()
        slots = [
            (op.layer_id, op.phys_slot_a, op.phys_slot_b, op.logical_a, op.logical_b)
            for op in plan
        ]
        signature = hashlib.sha256(repr((slots, schema)).encode()).digest()
        return signature, sends, receives, size

    @staticmethod
    def typed_view(buffer, offset, tensor):
        length = tensor.numel() * tensor.element_size()
        return buffer.narrow(0, offset, length).view(tensor.dtype).reshape(tensor.shape)

    def _expected_payloads(self, sends, receives):
        """Diagnostic-only digest rendezvous before any source slot is changed."""
        error, local = None, {}
        try:
            local = {(send.peer, send.offset): _tensor_digest(send.tensor) for send in sends}
        except Exception as exc:
            error = repr(exc)
        reports = self.gather((error, local))
        if any(err is not None for err, _ in reports):
            raise RuntimeError("Failed to hash source migration payloads")
        expected = {offset: digest for _, hashes in reports
                    for (peer, offset), digest in hashes.items() if peer == self.rank}
        errors = self.gather(set(expected) != {offset for _, offset in receives})
        if any(errors):
            raise RuntimeError("Diagnostic migration source/destination inventory mismatch")
        return expected

    def stage(self, plan, routed_weights):
        error = None
        signature, sends, receives, size = None, [], [], 0
        try:
            signature, sends, receives, size = self.describe(plan, routed_weights)
        except Exception as exc:
            error = str(exc)
        specs = self.gather((error, signature, size))
        errors, signatures, sizes = zip(*specs)
        if any(msg is not None for msg in errors) or len(set(signatures)) != 1:
            raise ValueError(f"Ranks disagree on migration plan or weight schema: {errors}")
        if max(sizes) > self.cap:
            logger.info("[PB-OEPLB] skipping plan: staging needs %d bytes/rank, cap=%d",
                        max(sizes), self.cap)
            return None

        expected_hashes = self._expected_payloads(sends, receives) if self.verify_bytes else None

        pointer, handle, buffer = None, None, None
        runtime = self.cuda.runtime
        try:
            if size:
                pointer = runtime.cudaMalloc(size)
                handle = self.cuda.export(pointer)
                buffer = torch.as_tensor(_CudaByteArray(pointer.value, size), device=f"cuda:{self.device}")
                if buffer.data_ptr() != pointer.value:
                    raise RuntimeError("CUDA IPC staging view did not alias its allocation")
        except Exception as exc:
            error = str(exc)
        exports = self.gather((error, handle))
        if any(msg is not None for msg, _ in exports):
            if pointer is not None:
                runtime.cudaFree(pointer)
            errors = [msg for msg, _ in exports if msg is not None]
            if all("out of memory" in msg.lower() for msg in errors):
                logger.warning("[PB-OEPLB] staging allocation failed; retaining placement: %s", errors)
                return None
            raise RuntimeError(f"Failed to export CUDA IPC staging: {errors}")

        peers = {}
        try:
            for peer in sorted({send.peer for send in sends if send.peer != self.rank}):
                peers[peer] = self.cuda.open(exports[peer][1])
        except Exception as exc:
            error = str(exc)
        errors = self.gather(error)
        if any(msg is not None for msg in errors):
            self.release(peers, pointer)
            raise RuntimeError(f"Could not open CUDA IPC peer staging: {errors}")

        done = None
        try:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                for tensor, peer, offset, pack_offset in sends:
                    if pack_offset is not None:
                        packed = self.typed_view(buffer, pack_offset, tensor)
                        packed.copy_(tensor)
                        tensor = packed
                    target = pointer.value if peer == self.rank else peers[peer]
                    self.cuda.copy(target + offset, tensor.data_ptr(),
                                   tensor.numel() * tensor.element_size(), self.stream)
                done = self.stream.record_event()
        except Exception as exc:
            error = repr(exc)
            logger.critical("[PB-OEPLB] staging failed on rank %d: %s", self.rank, error)
        # No rendezvous after enqueue: the next forward can now start. Keep
        # every export live even after an error until the ranks agree to stop.
        return _StagedPlan(plan, pointer, peers, buffer, receives, sends, done, error, expected_hashes)

    def release(self, peers, pointer, error=None):
        # CUDA IPC requires ALL importers to close before any owner frees an export.
        try:
            for mapped in peers.values():
                self.cuda.close(mapped)
        except Exception as exc:
            error = repr(exc)
        errors = self.gather(error)
        if any(msg is not None for msg in errors):
            raise RuntimeError(f"CUDA IPC install or close failed; terminating workers: {errors}")
        if pointer is not None:
            self.cuda.runtime.cudaFree(pointer)

    def install(self, pending, *, discard=False):
        # The intervening forward can use multiple streams, including DeepEP.
        # Joining all local readers/writers here leaves its overlap window intact.
        error = pending.stage_error
        if error is None:
            try:
                pending.done.synchronize()
                torch.cuda.synchronize(self.device)
            except Exception as exc:
                error = repr(exc)
        errors = self.gather(error)
        if any(msg is not None for msg in errors):
            # Earlier copies may have been submitted. Terminate the workers
            # together; retrying or freeing a peer export would be unsafe.
            raise RuntimeError(f"CUDA IPC migration failed before commit: {errors}")
        if discard:
            # At shutdown there may be no subsequent forward to activate the map.
            # Leave the live weights unchanged and retire the shared allocation.
            self.release(pending.peers, pending.pointer)
            return None
        try:
            for destination, offset in pending.receives:
                destination.copy_(self.typed_view(pending.buffer, offset, destination))
            torch.cuda.current_stream(self.device).synchronize()
            if pending.expected_hashes is not None:
                for destination, offset in pending.receives:
                    if _tensor_digest(destination) != pending.expected_hashes[offset]:
                        raise RuntimeError("Live migration payload differs from source bytes")
                logger.info("[AERO-DIAGNOSTIC] IPC byte audit passed: rank=%d tensors=%d",
                            self.rank, len(pending.receives))
        except Exception as exc:
            error = repr(exc)
        self.release(pending.peers, pending.pointer, error)
        return pending.plan


class AsyncSwapExecutor:
    """Exchange expert weights at a forward boundary or overlap staged IPC copies."""

    def __init__(
        self, model_runner, my_rank: int, num_local: int, async_migration=False,
        max_staging_bytes=1024 * 1024 * 1024,
    ):
        self.model_runner = model_runner
        self.my_rank = my_rank
        self.num_local = num_local
        self.async_migration = async_migration
        self.ipc = _IpcMigration(my_rank, num_local, max_staging_bytes) if async_migration else None
        self.pending = None

    @property
    def busy(self) -> bool:
        return self.pending is not None
    def _get_routed_weights(self):
        """Model-agnostic access to routed expert weights."""
        model = self.model_runner.model
        if hasattr(model, "routed_experts_weights_of_layer"):
            return model.routed_experts_weights_of_layer
        result = {}
        layers = getattr(getattr(model, "model", model), "layers", None)
        if layers is None:
            raise RuntimeError("PB-OEPLB async_swapper: cannot find model.layers")
        for layer_id, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "get_moe_weights"):
                result[layer_id] = mlp.get_moe_weights()
        return result

    @torch.no_grad()
    def begin(self, plan):
        if self.busy:
            raise RuntimeError("A migration is already in flight")
        routed_weights = self._get_routed_weights()
        if self.async_migration:
            self.pending = self.ipc.stage(plan, routed_weights)
            return self.busy

        _t_begin = time.perf_counter()
        p2p_ops, writes = [], []
        # VERIFY-WEIGHT-MOVE: checksum before swap
        if plan and (self.my_rank == plan[0].rank_a or self.my_rank == plan[0].rank_b):
            op0 = plan[0]
            w0 = routed_weights[op0.layer_id]
            la0 = op0.phys_slot_a - op0.rank_a * self.num_local
            lb0 = op0.phys_slot_b - op0.rank_b * self.num_local
            local_slot = la0 if self.my_rank == op0.rank_a else lb0
            checksum_before = float(w0[0][local_slot].float().sum().item())
            logger.info(f"[VERIFY-WEIGHT-MOVE] rank={self.my_rank} BEFORE swap "
                        f"layer={op0.layer_id} phys_a={op0.phys_slot_a}(rank{op0.rank_a}) "
                        f"phys_b={op0.phys_slot_b}(rank{op0.rank_b}) "
                        f"my_local_slot={local_slot} weight0_checksum={checksum_before:.6f}")
            self._verify_checksum_before = checksum_before
            self._verify_local_slot = local_slot
            self._verify_layer_id = op0.layer_id
        else:
            self._verify_checksum_before = None

        # Compose sequential swaps before posting a single exchange. An expert
        # can appear in multiple swaps, so every send uses the original slot.
        for (layer, dst), src in sorted(final_slot_sources(plan).items()):
            src_rank, src_slot = divmod(src, self.num_local)
            dst_rank, dst_slot = divmod(dst, self.num_local)
            if self.my_rank not in (src_rank, dst_rank):
                continue
            for weight in routed_weights[layer]:
                if src_rank == dst_rank:
                    writes.append((weight[dst_slot], weight[src_slot].clone()))
                elif self.my_rank == src_rank:
                    p2p_ops.append(dist.P2POp(dist.isend, weight[src_slot].contiguous(), dst_rank))
                else:
                    destination = weight[dst_slot]
                    temp = torch.empty_like(destination, memory_format=torch.contiguous_format)
                    writes.append((destination, temp))
                    p2p_ops.append(dist.P2POp(dist.irecv, temp, src_rank))
        _t_alloc = time.perf_counter()
        if p2p_ops:
            # NCCL allocates channel buffers outside the PyTorch caching allocator.
            torch.cuda.empty_cache()
            requests = dist.batch_isend_irecv(p2p_ops)
            for request in requests:
                request.wait()
        _t_p2p = time.perf_counter()
        for destination, source in writes:
            destination.copy_(source)
        # VERIFY-WEIGHT-MOVE: checksum after swap
        if getattr(self, '_verify_checksum_before', None) is not None:
            w0 = routed_weights[self._verify_layer_id]
            checksum_after = float(w0[0][self._verify_local_slot].float().sum().item())
            changed = abs(checksum_after - self._verify_checksum_before) > 1e-3
            logger.info(f"[VERIFY-WEIGHT-MOVE] rank={self.my_rank} AFTER swap "
                        f"layer={self._verify_layer_id} local_slot={self._verify_local_slot} "
                        f"weight0_checksum_before={self._verify_checksum_before:.6f} "
                        f"weight0_checksum_after={checksum_after:.6f} "
                        f"CHANGED={changed}")
            self._verify_checksum_before = None

        _t_done = time.perf_counter()
        logger.info(f"[PB-OEPLB-TIMING] begin(): temp_alloc={(_t_alloc-_t_begin)*1000:.1f}ms "
                    f"batch_isend_irecv={(_t_p2p-_t_alloc)*1000:.1f}ms "
                    f"copy={(_t_done-_t_p2p)*1000:.1f}ms "
                    f"total_begin={(_t_done-_t_begin)*1000:.1f}ms n_ops={len(plan)}")

        self.pending = plan
        return True

    @torch.no_grad()
    def try_finish(self, force_wait: bool = False):
        """Commit async only at an agreed boundary, never on a rank-local event query."""
        if self.pending is None:
            return None
        if self.async_migration:
            if not force_wait:
                return None
            plan = self.ipc.install(self.pending)
        else:
            plan = self.pending
        self.pending = None
        return plan
