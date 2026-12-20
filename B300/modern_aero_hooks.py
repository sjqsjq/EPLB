"""Modern SGLang 1.0.1 single-node hooks, installed only in a private source copy.

One active, single-copy DeepEP normal group. Fail closed on graph capture,
unverified per-expert parameters, missing layer IDs, or a changed alignment.
"""
import logging
import os
from types import SimpleNamespace

import torch

logger = logging.getLogger(__name__)
_active = None


def resolve_padding_alignment(cfg, runner):
    return "fixed", runner.aero_alignment, False


def supported_layout(name, param):
    if not param.numel() or param.layout != torch.strided:
        return False
    if param.is_contiguous():
        return True
    # Blackwell DeepGEMM packs four UE8M0 bytes into each int32, then
    # transposes the last two axes. Require independent, dense expert slots.
    # IPC packs one logical slot, and copies back through the original stride.
    return (name in ("w13_weight_scale_inv", "w2_weight_scale_inv")
            and param.ndim == 3 and param.dtype == torch.int32
            and param.stride() == (param.shape[1] * param.shape[2], 1, param.shape[1]))


def check_weights(model, routed, first, layers, slots, fp4):
    expected = {"w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"}
    if set(routed) != set(range(first, layers)):
        raise ValueError("Routed expert layer set differs from the checkpoint")
    for layer_id, views in routed.items():
        mlp = model.model.layers[layer_id].mlp
        if mlp.num_fused_shared_experts != 0 or mlp.shared_experts is None or getattr(mlp, "is_hash", False):
            raise ValueError(f"layer {layer_id}: fused, missing shared or hash expert")
        params = {n: p for n, p in mlp.experts.named_parameters() if n != "correction_bias"}
        if set(params) != expected or len(views) != 4:
            raise ValueError(f"layer {layer_id}: unverified parameter set {sorted(params)}")
        for name, param in params.items():
            if (not param.ndim or param.shape[0] != slots or not supported_layout(name, param)
                    or sum(v.is_set_to(param) for v in views) != 1):
                raise ValueError(f"layer {layer_id}: stale or unsupported {name} "
                                 f"shape={tuple(param.shape)} stride={param.stride()} dtype={param.dtype}")
            if layer_id == first:
                logger.info("[AERO] verified %s shape=%s stride=%s dtype=%s", name,
                            tuple(param.shape), param.stride(), param.dtype)
            if name.endswith("_weight"):
                dtypes = (torch.uint8, torch.int8) if fp4 else (torch.float8_e4m3fn,)
                if param.dtype not in dtypes:
                    raise ValueError(f"layer {layer_id}: {name} has dtype {param.dtype}")
        for name, value in mlp.experts.named_buffers():
            if value is not None and value.ndim and value.shape[0] == slots:
                raise ValueError(f"layer {layer_id}: review additional expert buffer {name}")


def snapshot_slots(tensors, slots, a, b, rank):
    if a // slots == b // slots:
        raise ValueError("Expected one cross-rank pair")
    moved = {a, b}
    watched = moved | {s + delta for s in moved for delta in (-1, 1)
                       if (s + delta) // slots == s // slots}
    # Retain byte copies on the two participating GPUs until after rollback.
    return {(s, i): t[s % slots].detach().contiguous().view(torch.uint8).clone()
            for s in watched if s // slots == rank for i, t in enumerate(tensors)}


def verify_slots(tensors, slots, a, b, snapshot, restored):
    count = 0
    for (s, i), original in snapshot.items():
        if not restored and s in (a, b):
            continue
        current = tensors[i][s % slots].detach().contiguous().view(torch.uint8)
        if not torch.equal(original, current):
            raise RuntimeError(f"Changed watched slot {s} tensor {i}, restored={restored}")
        count += 1
    return count


def watch_diagnostic_pair(ctrl):
    executor = ctrl.async_executor
    begin = executor.begin

    def before_swap(plan):
        if len(plan) != 1:
            raise RuntimeError("Diagnostic expected one pair")
        op = plan[0]
        if ctrl.total_swaps == 0:
            tensors = executor._get_routed_weights()[op.layer_id]
            ctrl.snapshot = snapshot_slots(tensors, ctrl.num_local, op.phys_slot_a,
                                           op.phys_slot_b, executor.my_rank)
        return begin(plan)
    executor.begin = before_swap


def verify_diagnostic_pair(ctrl, restored):
    op = ctrl.rollback
    executor = ctrl.async_executor
    error, count = None, 0
    try:
        tensors = executor._get_routed_weights()[op.layer_id]
        count = verify_slots(tensors, ctrl.num_local, op.phys_slot_a,
                             op.phys_slot_b, ctrl.snapshot, restored)
    except Exception as exc:
        error = str(exc)
    reports = executor.ipc.gather((error, count))
    if any(msg for msg, n in reports) or sum(n for msg, n in reports) < (16 if restored else 8):
        raise RuntimeError(f"Diagnostic neighbor or rollback audit failed: {reports}")
    logger.info("[AERO-DIAGNOSTIC] watched slots verified restored=%s tensors=%d", restored, count)
    if restored:
        ctrl.snapshot.clear()


def init(runner):
    from sglang.srt.runtime_context import get_parallel, get_exec
    from sglang.srt.layers.moe.token_dispatcher.deepep import _DeepEPDispatcherImplNormal
    from .config import PBOEPLBConfig
    from .controller import PBOEPLBController
    p = get_parallel()
    args = SimpleNamespace(**runner.server_args.resolved_dict())
    moe = get_exec().moe
    hf = runner.model_config.hf_config
    spec = (hf.num_hidden_layers, hf.n_routed_experts, hf.num_experts_per_tok)
    if spec not in ((78, 256, 8), (40, 384, 6)) or getattr(hf, "num_hash_layers", 0):
        raise ValueError("Unsupported modern MoE layout")
    if (p.tp_size, p.attn_dp_size, p.attn_tp_size, p.attn_cp_size, p.moe_ep_size) != (8, 8, 1, 1, 8):
        raise ValueError("Require TP8, attention DP8, CP1 and EP8")
    if (moe.moe_a2a_backend != "deepep" or moe.deepep_mode != "normal" or
            moe.ep_dispatch_algorithm != "static" or moe.enable_eplb or runner.is_draft_worker
            or not args.disable_prefill_cuda_graph or not args.disable_decode_cuda_graph
            or not args.disable_shared_experts_fusion or args.speculative_algorithm
            or args.enable_two_batch_overlap or getattr(args, "enable_single_batch_overlap", False)):
        raise ValueError("Require eager single-copy static DeepEP normal without overlap or drafts")
    if spec[0] == 40 and os.environ.get("SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS") != "0":
        raise ValueError("V4.1 tail graph must be off")
    if os.environ.get("SGLANG_OPT_DEEPGEMM_MEGA_GATE") != "0":
        raise ValueError("Cannot use a cached MegaGate dispatch map")
    # This version's normal dispatcher computes alignment without instance state.
    alignment = _DeepEPDispatcherImplNormal._expert_alignment(None)
    if alignment != 128:
        raise ValueError(f"Unverified DeepEP padding {alignment}")
    proxy = SimpleNamespace(model=runner.model, model_config=runner.model_config,
                            moe_ep_rank=p.moe_ep_rank, aero_alignment=alignment,
                            server_args=SimpleNamespace(**(vars(args) | {"dp_size": p.attn_dp_size})))
    diagnostic = os.getenv("AERO_VERIFY_MIGRATION_BYTES") == "1"
    cfg = PBOEPLBConfig(enable_aero=True, migration_staging_mib=4096,
                        max_total_ops=1 if diagnostic else 300, min_swap_ops=1 if diagnostic else 8)
    ctrl = PBOEPLBController(cfg, proxy)
    ctrl.first_moe, ctrl.topk = (3 if spec[0] == 78 else 0), spec[2]
    ctrl.diagnostic = diagnostic
    if diagnostic:
        ctrl.initial_layout = ctrl._meta.physical_to_logical_map_cpu.clone()
        if not torch.equal(ctrl.initial_layout, torch.arange(spec[1]).expand(spec[0], -1)):
            raise RuntimeError("one-pair test requires the trivial placement")
        ctrl.rollback = None
        watch_diagnostic_pair(ctrl)
    if (ctrl.num_layers, ctrl.num_logical_experts) != spec[:2]:
        raise ValueError("Wrong live metadata dimensions")
    error = None
    try:
        check_weights(runner.model, ctrl.async_executor._get_routed_weights(), ctrl.first_moe,
                      ctrl.num_layers, ctrl.num_local, spec[0] == 40)
    except Exception as exc:
        error = str(exc)
    errors = ctrl.async_executor.ipc.gather(error)
    if any(errors):
        raise RuntimeError(f"Live layout rejected: {errors}")
    logger.info("[AERO] modern weights verified layers=%d slots=%d diagnostic=%s",
                ctrl.num_layers-ctrl.first_moe, ctrl.num_local, diagnostic)
    return ctrl


def start(runner, batch):
    global _active
    if os.getenv("B300_MODERN_AERO") != "1":
        return
    if _active is None:
        _active = init(runner)
    ctrl = _active
    if batch.global_num_token_non_padded_cpu is None or batch.forward_mode.is_mixed():
        raise RuntimeError("Missing or mixed real token count")
    ctrl.layers_seen = set()
    ctrl.dispatch_count = 0
    ctrl.route_checks = []
    ctrl.original = None
    ctrl.moved_hit = None
    ctrl.on_forward_pass_start(batch)


def logical(ids):
    c = _active
    if c is not None and c._forward_started and c.diagnostic and c._should_record_this_batch:
        c.original = ids[:c._sample_rows].clone()


def physical(ids, layer, info):
    c = _active
    if c is None or not c._forward_started or not c._should_record_this_batch:
        return
    if (layer is None or layer not in range(c.first_moe, c.num_layers) or layer in c.layers_seen
            or info is None or info.ep_dispatch_algorithm != "static"
            or ids.ndim != 2 or ids.shape[1] != c.topk or ids.shape[0] < c._sample_rows):
        raise RuntimeError(f"Unexpected layer or top-k shape at {layer}: {ids.shape}")
    c.layers_seen.add(layer)
    if c.diagnostic:
        x = ids[:c._sample_rows].long()
        valid = ((x >= 0) & (x < c.num_physical_experts)).all()
        actual = c._meta.physical_to_logical_map[layer, x.clamp(0, c.num_physical_experts-1)]
        c.route_checks.append(valid & (actual == c.original).all())
        if c.total_swaps == 1 and layer == c.rollback.layer_id:
            c.moved_hit = ((x == c.rollback.phys_slot_a) | (x == c.rollback.phys_slot_b)).any()
    c.record_next_layer(ids, layer_id=layer)


def dispatch(alignment):
    c = _active
    if c is not None and c._forward_started:
        if alignment != c.model_runner.aero_alignment:
            raise RuntimeError("Actual DeepEP dispatch alignment changed")
        c.dispatch_count += 1
    return alignment


def end(batch):
    c = _active
    if c is None:
        return
    if c._should_record_this_batch:
        if len(c.layers_seen) != c.num_layers-c.first_moe or c.dispatch_count != len(c.layers_seen):
            raise RuntimeError(f"Incomplete routing or dispatch: {len(c.layers_seen)}, {c.dispatch_count}")
        if c.diagnostic:
            if not torch.stack(c.route_checks).all().item():
                raise RuntimeError("Physical routes do not map to the selected logical IDs")
    previous = c.total_swaps
    c.on_forward_pass_end(batch)
    if not c.diagnostic:
        return
    if previous == 0 and c.total_swaps == 1:
        from .rebalancer import SwapOp
        current = c._meta.physical_to_logical_map_cpu
        [(layer, a), (other, b)] = (current != c.initial_layout).nonzero().tolist()
        if layer != other or int(current[layer, a]) != b or int(current[layer, b]) != a:
            raise RuntimeError("Unexpected one-pair placement")
        c.rollback = SwapOp(layer, a, b, a//c.num_local, b//c.num_local, b, a, 0.0)
        verify_diagnostic_pair(c, False)
        # This separate byte-audit session is limited to one swap and its inverse.
        c.cfg.min_swap_ops = c.cfg.max_total_ops + 1
    elif previous == 1:
        hit = c.moved_hit is not None and bool(c.moved_hit.item())
        if any(c.async_executor.ipc.gather(hit)):
            logger.info("[AERO-DIAGNOSTIC] post-commit physical routes verified")
            if not c._issue_swap([c.rollback]):
                raise RuntimeError("Cannot stage diagnostic rollback")
            c.finish_pending_migration()
            if not torch.equal(c._meta.physical_to_logical_map_cpu, c.initial_layout):
                raise RuntimeError("Rollback did not restore the original layout")
            verify_diagnostic_pair(c, True)
            logger.info("[AERO-DIAGNOSTIC] original placement restored")
