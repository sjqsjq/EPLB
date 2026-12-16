"""One vLLM worker, one local GPU. Keep route counting and map commits in step."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from OEPLB.src.async_swapper import _IpcMigration
from OEPLB.src.paper_scheduler import PaperScheduler
from .policy import aggregate, plan_window, prompt_mask, sample_turn


def map_id(mapping):
    return hashlib.sha256(np.ascontiguousarray(mapping, dtype=np.int64).tobytes()).hexdigest()[:16]


def emit(rank, **fields):
    path = Path(os.environ["AERO_EVENT_DIR"]) / f"rank{rank}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(dict(rank=rank, wall_ns=time.time_ns(), **fields),
                         allow_nan=False, separators=(",", ":")), file=f)


@contextmanager
def observe_triton(callback):
    """Scope both references to this worker's eager forward. Never edit site-packages."""
    root = "vllm.model_executor.layers.fused_moe."
    modules = [importlib.import_module(root + suffix) for suffix in
               ("fused_moe", "experts.triton_moe")]
    old = [mod._prepare_expert_assignment for mod in modules]

    def instrument(original):
        @wraps(original)
        def measured(topk_ids, config, num_tokens, top_k_num, global_num_experts,
                     expert_map, *args, **kwargs):
            callback(topk_ids, int(config["BLOCK_SIZE_M"]), num_tokens, top_k_num,
                     global_num_experts, expert_map)
            return original(topk_ids, config, num_tokens, top_k_num, global_num_experts,
                            expert_map, *args, **kwargs)
        return measured

    try:
        for mod, fn in zip(modules, old):
            mod._prepare_expert_assignment = instrument(fn)
        yield
    finally:
        for mod, fn in zip(modules, old):
            mod._prepare_expert_assignment = fn


def count_mixed(target, ids, mask):
    """Mixed prefill/decode batch, after logical-to-physical routing."""
    target.scatter_add_(0, ids.reshape(-1).long(),
                        mask[:, None].expand_as(ids).reshape(-1))


class Runtime:
    def __init__(self, runner):
        from vllm.distributed import get_ep_group
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        self.state = runner.eplb_state
        p = runner.parallel_config
        if (self.state is None or len(self.state.model_states) != 1
                or self.state.is_async or self.state.should_record_tensor is None
                or p.tensor_parallel_size != 8 or p.data_parallel_size != 1
                or p.pipeline_parallel_size != 1 or p.use_sequence_parallel_moe
                or p.enable_dbo or p.enable_elastic_ep or runner.speculative_config
                or not runner.model_config.enforce_eager or p.expert_placement_strategy != "linear"):
            raise RuntimeError("AERO requires V1 eager TP8/EP8 DP1 PP1, linear, single-model synchronous EPLB config")
        self.ms = next(iter(self.state.model_states.values()))
        self.model = self.ms.model
        self.ep = get_ep_group()
        self.group = self.ep.device_group
        self.rank, self.world = self.group.rank(), self.group.size()
        self.mapping = self.ms.physical_to_logical_map.cpu().numpy().copy()
        self.layers, experts = self.mapping.shape
        self.local = self.model.num_local_physical_experts
        if (self.world != 8 or experts != 128 or self.local != 16 or
                self.model.num_redundant_experts != 0 or
                not np.all(self.mapping == np.arange(experts)) or
                self.layers != len(self.model.expert_weights) or
                runner.model_config.dtype != torch.bfloat16):
            raise RuntimeError("expected BF16, 128 physical experts, 16 per rank, no replicas, initial identity")
        self.owned = slice(self.rank * self.local, (self.rank + 1) * self.local)
        self.schedule = PaperScheduler(self.world)
        self.step = self.elapsed = 0
        self.pending = None
        self.record = False
        self.minimum = int(os.environ.get("AERO_MIN_SWAPS", "8"))
        self.budget = int(os.environ.get("AERO_BUDGET", "300"))
        self.min_tokens = int(os.environ.get("AERO_MIN_TOKENS", "32"))
        self.cap = int(os.environ.get("AERO_STAGING_MIB", "1024")) * 1024 ** 2
        if not 0 < self.minimum <= self.budget or self.min_tokens < 1 or self.cap < 1:
            raise ValueError("invalid AERO parameters")
        self.ipc = _IpcMigration(self.rank, self.local, self.cap,
                                 cpu_group=self.ep.cpu_group, runtime_factory=CudaRTLibrary)
        self.counts = self.ms.expert_load_pass
        self.counts.zero_()
        self.window = self.counts.new_zeros((self.schedule.regular_window, *self.counts.shape))
        self.history, self.alignments, self.sizes = [], [], []
        self.commits = 0
        self.mask = None
        self.state.should_record_tensor.fill_(False)
        self.native_record = False
        emit(self.rank, event="ready", layers=self.layers, experts=experts, local=self.local,
             block="observed", world=self.world, budget=self.budget, min_swaps=self.minimum,
             min_tokens=self.min_tokens, cap=self.cap, initial_map=map_id(self.mapping))

    def begin(self, scheduled, computed, prompt):
        self.total = int(np.sum(scheduled))
        self.prompt_rows, mask = prompt_mask(scheduled, computed, prompt)
        self.record = (self.prompt_rows >= self.min_tokens and
                       sample_turn(self.step, self.schedule.sample_interval))
        self.blocks = []
        self.mask = None
        if self.record and mask is not None:
            self.mask = torch.as_tensor(mask, device=self.counts.device, dtype=self.counts.dtype)
        # vLLM's fused mapping kernel can count a pure Prefill pass directly.
        # Mixed batches instead use the row mask at the expert assignment hook.
        native = self.record and self.mask is None
        if native != self.native_record:
            self.state.should_record_tensor.fill_(native)
            self.native_record = native

    def observe(self, ids, block, rows, k, experts, expert_map):
        layer = len(self.blocks)
        if (layer >= self.layers or block < 1 or k != 8 or experts != 128
                or expert_map is None or rows != self.total or tuple(ids.shape) != (rows, k)):
            raise RuntimeError(f"unsupported grouped GEMM layout or chunking: layer={layer}, "
                               f"rows={rows}/{self.total}, top_k={k}, experts={experts}")
        self.blocks.append(block)
        if self.mask is not None:
            count_mixed(self.counts[layer], ids, self.mask)

    def finish(self):
        self.step += 1
        self.elapsed += 1
        if self.record:
            if len(self.blocks) != self.layers:
                raise RuntimeError(f"Triton hook observed {len(self.blocks)} of {self.layers} layers")
            # TP8/DP1 sees the entire batch on each card. Use the executing
            # owner's slots exactly once and reduce the window at evaluation.
            self.window[len(self.sizes), :, self.owned].copy_(self.counts[:, self.owned])
            self.counts.zero_()
            self.alignments.append(self.blocks)
            self.history.append(self.mapping)
            self.sizes.append(self.prompt_rows)
        self.record = False
        self.mask = None
        if self.pending is not None:
            self.commit()
        if self.elapsed == self.schedule.window_size:
            self.evaluate()

    def evaluate(self):
        # Fixed-size messages detect inconsistent decisions before any conditional
        # transfer. No object collective runs on every Prefill or Decode pass.
        old = self.schedule.state
        signature = (self.step, self.sizes, self.alignments, old, map_id(self.mapping))
        checksum = hashlib.sha256(repr(signature).encode()).digest()
        agreed = self.ipc.gather(checksum)
        if len(set(agreed)) != 1:
            raise RuntimeError("AERO workers disagree about samples, block sizes or placement")
        n = len(self.sizes)
        data = self.window[:n]
        if n:
            dist.all_reduce(data, group=self.group)
        counts = data.cpu().numpy()
        start = time.perf_counter()
        raw, work, blocks = aggregate(counts, self.alignments, self.history,
                                      self.mapping, self.sizes, 8)
        info, plan = plan_window(self.schedule, self.mapping, raw, work, blocks,
                                 n, self.world, self.budget)
        ms = (time.perf_counter() - start) * 1000
        info.update(step=self.step, prev_state=old, window=self.elapsed, prefill_tokens=sum(self.sizes),
                    block_sizes=sorted({b for vector in self.alignments for b in vector}),
                    cpu_decision_ms=ms, active_map=map_id(self.mapping))
        target = plan if plan and len(plan.swaps) >= self.minimum else None
        vote = (self.schedule.state, map_id(target.placement) if target else None)
        if len(set(self.ipc.gather(vote))) != 1:
            raise RuntimeError("AERO workers disagree on next policy or placement")
        if target:
            started = time.perf_counter()
            staged = self.ipc.stage(target.swaps, self.model.expert_weights)
            info["stage_ms"] = 1000 * (time.perf_counter() - started)
            if staged is not None:
                self.pending = (staged, target.placement, self.step)
                info.update(action="staged", target_map=vote[1])
            else:
                info["action"] = "staging_skipped"
        else:
            info["action"] = "below_min_swaps" if info["planned"] else "no_change"
        emit(self.rank, event="window", **info)
        data.zero_()
        self.history.clear()
        self.sizes.clear()
        self.alignments.clear()
        self.elapsed = 0

    def commit(self):
        from vllm.distributed.eplb.eplb_state import _commit_eplb_maps
        staged, target, planned_at = self.pending
        start = time.perf_counter()
        ops = self.ipc.install(staged)
        # vLLM derives the inverse map and the replica counts from the CPU map.
        _commit_eplb_maps(self.ms, torch.from_numpy(target))
        inv = self.ms.logical_to_physical_map[..., 0]
        valid = torch.equal(inv.cpu(), torch.from_numpy(np.argsort(target, axis=1)))
        if not all(self.ipc.gather(valid)):
            raise RuntimeError("invalid logical-to-physical map after installation")
        self.pending = None
        self.mapping = target
        self.commits += 1
        emit(self.rank, event="commit", step=self.step, planned_at=planned_at,
             active_map=map_id(self.mapping), swaps=len(ops),
             commit_ms=1000*(time.perf_counter()-start))

    def shutdown(self):
        # A last-batch plan with no intervening forward cannot earn any savings.
        # Do not present a shutdown drain as an in-service commit.
        if self.pending is not None:
            staged, _, planned_at = self.pending
            self.ipc.install(staged, discard=True)
            emit(self.rank, event="shutdown_drain", step=self.step, planned_at=planned_at)
            self.pending = None
