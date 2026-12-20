#!/usr/bin/env python3
"""Idempotent OEPLB integration patcher for a fresh SGLang 0.5.6.post2 install."""
import os
import sys
from importlib.util import find_spec

S = os.path.join(os.path.dirname(find_spec("sglang").origin), "srt")
updates = {}

def patch(path, edits):
    p = os.path.join(S, path)
    src = open(p).read()
    orig = src
    for tag, anchor, insert, mode in edits:
        if tag in src:
            print(f"  [skip] {path}: '{tag}' already present"); continue
        if anchor not in src:
            print(f"  [FAIL] {path}: anchor not found:\n    {anchor[:80]!r}"); sys.exit(1)
        if mode == "after":
            src = src.replace(anchor, anchor + insert, 1)
        elif mode == "replace":
            src = src.replace(anchor, insert, 1)
        print(f"  [ok]   {path}: inserted '{tag}'")
    if src != orig:
        compile(src, p, "exec")
        updates[p] = src

# ---- server_args.py ----
DATACLASS = """
    # PB-OEPLB (online expert placement load balancer)
    enable_pb_oeplb: bool = False
    pb_oeplb_threshold_ratio: float = 1.02
    pb_oeplb_max_swaps_per_layer: int = 64
    pb_oeplb_min_prefill_tokens: int = 256
    pb_oeplb_max_total_swap_layers: int = 94
    pb_oeplb_max_total_ops: int = 300
    pb_oeplb_min_swap_ops: int = 8
    pb_oeplb_always_record: bool = False
    pb_oeplb_sync_window: int = 8
    pb_oeplb_decay_factor: float = 0.5
    pb_oeplb_min_record_tokens: int = 32
    pb_oeplb_adaptive_window: bool = False
    pb_oeplb_window_floor: int = 32
    pb_oeplb_window_shift_cos: float = 0.85
    pb_oeplb_window_stable_cos: float = 0.95
    pb_oeplb_window_shift_confirm: int = 1
    pb_oeplb_window_stable_confirm: int = 2
    pb_oeplb_calibrate_adaptive_sensitivity: bool = False
    pb_oeplb_calibration_forwards: int = 256"""

STATIC_OLD = '''        if (self.enable_eplb or (self.init_expert_location != "trivial")) and (
            self.ep_dispatch_algorithm is None
        ):
            self.ep_dispatch_algorithm = "static"

        if self.enable_eplb:
            assert self.ep_size > 1'''
STATIC_NEW = '''        if (self.enable_eplb or self.enable_pb_oeplb or (self.init_expert_location != "trivial")) and (
            self.ep_dispatch_algorithm is None
        ):
            self.ep_dispatch_algorithm = "static"

        if self.enable_eplb:
            assert self.ep_size > 1

        if self.enable_pb_oeplb:
            assert not self.enable_eplb, (
                "--enable-pb-oeplb and --enable-eplb are mutually exclusive."
            )
            assert self.ep_size > 1, "PB-OEPLB requires expert parallelism (ep_size > 1)."'''

ARG_ANCHOR = '''        parser.add_argument(
            "--enable-eplb",
            action="store_true",
            help="Enable EPLB algorithm",
        )'''
ARGS = '''
        # PB-OEPLB (online expert placement load balancer)
        parser.add_argument("--enable-pb-oeplb", action="store_true",
            help="Enable PB-OEPLB (online expert placement load balancer).")
        parser.add_argument("--pb-oeplb-threshold-ratio", type=float,
            default=ServerArgs.pb_oeplb_threshold_ratio, help="Imbalance ratio threshold to trigger a swap.")
        parser.add_argument("--pb-oeplb-max-swaps-per-layer", type=int,
            default=ServerArgs.pb_oeplb_max_swaps_per_layer, help="Max swaps per layer per decision window.")
        parser.add_argument("--pb-oeplb-min-prefill-tokens", type=int,
            default=ServerArgs.pb_oeplb_min_prefill_tokens, help="Min accumulated prefill tokens before deciding a swap.")
        parser.add_argument("--pb-oeplb-max-total-swap-layers", type=int,
            default=ServerArgs.pb_oeplb_max_total_swap_layers, help="Max layers touched by the global swap budget.")
        parser.add_argument("--pb-oeplb-max-total-ops", type=int,
            default=ServerArgs.pb_oeplb_max_total_ops, help="Max total swap ops per decision window.")
        parser.add_argument("--pb-oeplb-min-swap-ops", type=int,
            default=ServerArgs.pb_oeplb_min_swap_ops, help="Skip swap plan smaller than this.")
        parser.add_argument("--pb-oeplb-always-record", action="store_true",
            help="Record routing on decode batches too (default: prefill-only).")
        parser.add_argument("--pb-oeplb-sync-window", type=int,
            default=ServerArgs.pb_oeplb_sync_window, help="Forward passes between decision windows.")
        parser.add_argument("--pb-oeplb-decay-factor", type=float,
            default=ServerArgs.pb_oeplb_decay_factor, help="Exponential decay factor for load history.")
        parser.add_argument("--pb-oeplb-min-record-tokens", type=int,
            default=ServerArgs.pb_oeplb_min_record_tokens, help="Skip recording prefill batch smaller than this.")
        parser.add_argument("--pb-oeplb-adaptive-window", action="store_true",
            help="Enable adaptive sync window (shrink on shift, grow when stable).")
        parser.add_argument("--pb-oeplb-window-floor", type=int,
            default=ServerArgs.pb_oeplb_window_floor, help="Min sync window when adaptive shrinks.")
        parser.add_argument("--pb-oeplb-window-shift-cos", type=float,
            default=ServerArgs.pb_oeplb_window_shift_cos, help="cos_sim below this = workload shift.")
        parser.add_argument("--pb-oeplb-window-stable-cos", type=float,
            default=ServerArgs.pb_oeplb_window_stable_cos, help="cos_sim above this = stable.")
        parser.add_argument("--pb-oeplb-window-shift-confirm", type=int,
            default=ServerArgs.pb_oeplb_window_shift_confirm, help="Consecutive low-cos windows to confirm shift.")
        parser.add_argument("--pb-oeplb-window-stable-confirm", type=int,
            default=ServerArgs.pb_oeplb_window_stable_confirm, help="Consecutive high-cos windows to confirm stable.")
        parser.add_argument("--pb-oeplb-calibrate-adaptive-sensitivity", action="store_true",
            help="Calibrate adaptive window sensitivity from prefill:decode ratio.")
        parser.add_argument("--pb-oeplb-calibration-forwards", type=int,
            default=ServerArgs.pb_oeplb_calibration_forwards, help="Forwards for sensitivity calibration.")'''

# Keep these edits separate from the original PB-OEPLB anchors so an
# installation that already has the older hooks can also be upgraded.
AERO_INIT = '''        if self.enable_aero:
            # Use the existing integration hooks, not a second placement manager.
            if self.enable_eplb or self.ep_num_redundant_experts:
                raise ValueError("--enable-aero requires exclusive placement control and no redundant experts.")
            if self.ep_dispatch_algorithm not in (None, "static"):
                raise ValueError("--enable-aero requires static expert dispatch.")
            self.enable_pb_oeplb = True
            self.ep_dispatch_algorithm = "static"

'''
AERO_VALIDATION = '''
        if self.pb_oeplb_async_migration and not self.enable_pb_oeplb:
            raise ValueError("--pb-oeplb-async-migration requires --enable-pb-oeplb.")
        if (self.pb_oeplb_migration_staging_mib is not None
                and self.pb_oeplb_migration_staging_mib <= 0):
            raise ValueError("--pb-oeplb-migration-staging-mib must be positive.")'''

patch("server_args.py", [
    ("enable_pb_oeplb: bool", "    enable_eplb: bool = False", DATACLASS, "after"),
    ("self.enable_pb_oeplb or", STATIC_OLD, STATIC_NEW, "replace"),
    ('parser.add_argument("--enable-pb-oeplb"', ARG_ANCHOR, ARGS, "after"),
    ("enable_aero: bool", "    enable_pb_oeplb: bool = False",
     "\n    enable_aero: bool = False", "after"),
    ("pb_oeplb_async_migration: bool", "    enable_pb_oeplb: bool = False",
     "\n    pb_oeplb_async_migration: bool = False", "after"),
    ("pb_oeplb_migration_staging_mib: Optional[int]", "    enable_pb_oeplb: bool = False",
     "\n    pb_oeplb_migration_staging_mib: Optional[int] = None", "after"),
    ("if self.enable_aero:", '        if self.model_path.lower() in ["none", "dummy"]:',
     AERO_INIT + '        if self.model_path.lower() in ["none", "dummy"]:', "replace"),
    ("if self.pb_oeplb_async_migration and not self.enable_pb_oeplb:",
     "    def _handle_eplb_and_dispatch(self):", AERO_VALIDATION, "after"),
    ('"--enable-aero"', ARG_ANCHOR,
     '\n        parser.add_argument("--enable-aero", action="store_true",'
     '\n            help="Enable AERO with padded work, adaptive scheduling and staged expert migration.")', "after"),
    ('"--pb-oeplb-async-migration"', ARG_ANCHOR,
     '\n        parser.add_argument("--pb-oeplb-async-migration", action="store_true",'
     '\n            help="Stage expert weights during the next forward using CUDA IPC.")', "after"),
    ('"--pb-oeplb-migration-staging-mib"', ARG_ANCHOR,
     '\n        parser.add_argument("--pb-oeplb-migration-staging-mib", type=int, default=None,'
     '\n            help="Per-GPU workspace limit for asynchronous migration, in MiB (default: 1024).")', "after"),
    ("pb_oeplb_padding_mode: Optional[str]", "    enable_pb_oeplb: bool = False",
     "\n    pb_oeplb_padding_mode: Optional[str] = None", "after"),
    ('"--pb-oeplb-padding-mode"', ARG_ANCHOR,
     '\n        parser.add_argument("--pb-oeplb-padding-mode", choices=("auto", "padded", "raw"),'
     '\n            default=None, help="Select the expert work signal used for placement.")', "after"),
])

# ---- model_runner.py ----
MR_INIT = """

        # PB-OEPLB (online expert placement load balancer)
        self.pb_oeplb_controller = None
        if self.server_args.enable_pb_oeplb and (not self.is_draft_worker):
            from sglang.srt.managers.pb_oeplb.config import PBOEPLBConfig
            from sglang.srt.managers.pb_oeplb.controller import PBOEPLBController

            self.pb_oeplb_controller = PBOEPLBController(
                PBOEPLBConfig.from_server_args(self.server_args), self
            )
            from sglang.srt.managers.pb_oeplb import set_pb_oeplb_controller

            set_pb_oeplb_controller(self.pb_oeplb_controller)"""

MR_FWD = """
        if self.pb_oeplb_controller is not None:
            self.pb_oeplb_controller.on_forward_pass_end(forward_batch)
"""

MR_DRAIN = '''    def finish_expert_migration_before_weight_update(self):
        controller = self.pb_oeplb_controller
        if controller is None or not controller.async_executor.async_migration:
            return
        # Administrative requests may run on another stream.
        torch.cuda.synchronize(self.gpu_id)
        controller.finish_pending_migration()
        torch.cuda.synchronize(self.gpu_id)

'''
DRAIN = '        self.finish_expert_migration_before_weight_update()\n'


def drain_before(anchor):
    return DRAIN + anchor, anchor, DRAIN + anchor, "replace"


patch("model_executor/model_runner.py", [
    ("self.pb_oeplb_controller = None",
     "        self.expert_location_updater = ExpertLocationUpdater()", MR_INIT, "after"),
    ("self.pb_oeplb_controller.on_forward_pass_start",
     "        self.forward_pass_id += 1\n",
     "\n        if self.pb_oeplb_controller is not None:\n"
     "            self.pb_oeplb_controller.on_forward_pass_start(forward_batch)\n", "after"),
    ("requires_eager_routing)\n            and self.graph_runner",
     "            and self.graph_runner\n            and self.graph_runner.can_run(forward_batch)",
     "            and not (self.pb_oeplb_controller and self.pb_oeplb_controller.requires_eager_routing)\n"
     "            and self.graph_runner\n            and self.graph_runner.can_run(forward_batch)", "replace"),
    ("requires_eager_routing)\n            and self.piecewise_cuda_graph_runner.can_run",
     "            and self.piecewise_cuda_graph_runner.can_run(forward_batch)",
     "            and not (self.pb_oeplb_controller and self.pb_oeplb_controller.requires_eager_routing)\n"
     "            and self.piecewise_cuda_graph_runner.can_run(forward_batch)", "replace"),
    ("self.pb_oeplb_controller.on_forward_pass_end",
     "        if self.eplb_manager is not None:\n            self.eplb_manager.on_forward_pass_end()\n",
     MR_FWD, "after"),
    ("def finish_expert_migration_before_weight_update(", "    def update_weights_from_disk(",
     MR_DRAIN + "    def update_weights_from_disk(", "replace"),
    drain_before('        logger.info(\n            f"Update engine weights online from disk begin. "'),
    drain_before('        assert group_name in self._model_update_group, ('),
    drain_before('        monkey_patch_torch_reductions()'),
    drain_before('        try:\n            from sglang.srt.checkpoint_engine.checkpoint_engine_worker import ('),
])

patch("managers/scheduler_update_weights_mixin.py", [
    ("self.tp_worker.model_runner.finish_expert_migration_before_weight_update()",
     "        if GPU_MEMORY_TYPE_WEIGHTS in tags:",
     "\n            self.tp_worker.model_runner.finish_expert_migration_before_weight_update()", "after"),
])

patch("managers/schedule_batch.py", [
    ("    pb_prefill_token_count: Optional[int] = None",
     "    reqs: Optional[List[Req]] = None\n    has_grammar: bool = False",
     "\n    pb_prefill_token_count: Optional[int] = None", "after"),
    ("pb_prefill_token_count=(", "        return ModelWorkerBatch(\n",
     "            pb_prefill_token_count=(\n"
     "                len(self.input_ids) - len(self.decoding_reqs)\n"
     "                if self.forward_mode.is_mixed() and self.decoding_reqs is not None else None\n"
     "            ),\n", "after"),
])

patch("model_executor/forward_batch_info.py", [
    ("    pb_prefill_token_count: Optional[int] = None",
     "    nsa_cp_metadata: Optional[NSAContextParallelMetadata] = None",
     "\n    pb_prefill_token_count: Optional[int] = None", "after"),
    ("pb_prefill_token_count=batch.pb_prefill_token_count",
     "        ret = cls(\n            forward_mode=batch.forward_mode,",
     "\n            pb_prefill_token_count=batch.pb_prefill_token_count,", "after"),
])

# ---- topk.py ----
patch("eplb/expert_location_dispatch.py", [
    ("layer_id: Optional[int] = None", "    num_physical_experts: int\n",
     "    layer_id: Optional[int] = None\n", "after"),
    ("layer_id=layer_id,", "            ep_dispatch_algorithm=ep_dispatch_algorithm,",
     "\n            layer_id=layer_id,", "after"),
])

TOPK = """

    from sglang.srt.managers.pb_oeplb import get_pb_oeplb_controller

    _pb_oeplb_ctrl = get_pb_oeplb_controller()
    if _pb_oeplb_ctrl is not None:
        _pb_oeplb_ctrl.record_next_layer(topk_ids)
"""
patch("layers/moe/topk.py", [
    ("get_pb_oeplb_controller",
     "    get_global_expert_distribution_recorder().on_select_experts(topk_ids=topk_ids)",
     TOPK, "after"),
    ("_pb_oeplb_ctrl.record_next_layer(topk_ids, layer_id=",
     "_pb_oeplb_ctrl.record_next_layer(topk_ids)",
     '_pb_oeplb_ctrl.record_next_layer(topk_ids, layer_id=getattr(expert_location_dispatch_info, "layer_id", None))',
     "replace"),
])

# In 0.5.6.post2, the fused Triton implementation chooses a new configuration
# for the final chunk when the batch exceeds 64K rows. Its top-k IDs have
# already passed through StandardDispatcher's physical-to-local mapping.
REPORT_TRITON = '''

def record_oeplb_triton_block(block_size, chunk_topk_ids=None, chunk_start=0):
    controller = get_pb_oeplb_controller()
    if controller is not None:
        # The synchronous fused op follows the top-k hook for the same layer.
        if chunk_topk_ids is None:
            controller.record_padding_block(None, block_size)
        else:
            controller.record_padding_chunk(None, chunk_topk_ids, block_size, chunk_start)


'''
patch("layers/moe/fused_moe_triton/fused_moe.py", [
    ("from sglang.srt.managers.pb_oeplb import get_pb_oeplb_controller",
     "from .moe_align_block_size import moe_align_block_size",
     "\nfrom sglang.srt.managers.pb_oeplb import get_pb_oeplb_controller", "after"),
    ("def record_oeplb_triton_block(", "def fused_experts_impl(",
     REPORT_TRITON + "def fused_experts_impl(", "replace"),
    ("curr_topk_ids if num_tokens > CHUNK_SIZE else None",
     '            curr_topk_ids, config["BLOCK_SIZE_M"], E\n        )',
     '\n        record_oeplb_triton_block(\n            config["BLOCK_SIZE_M"],'
     '\n            curr_topk_ids if num_tokens > CHUNK_SIZE else None, begin_chunk_idx,\n        )', "after"),
])

patch("layers/moe/token_dispatcher/deepep.py", [
    ("def normal_expert_alignment()", "logger = logging.getLogger(__name__)",
     "\n\ndef normal_expert_alignment() -> int:\n"
     "    return 128 if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM else 1\n", "after"),
    ("expert_alignment=normal_expert_alignment()", "expert_alignment=128 if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM else 1",
     "expert_alignment=normal_expert_alignment()", "replace"),
])

# ---- models/qwen3_moe.py: forward_normal must pass expert-location dispatch ----
# ROOT-CAUSE FIX: the non-DeepEP path (moe-a2a-backend none, used on A100) called
# self.topk(hidden_states, router_logits) WITHOUT expert_location_dispatch_info, so
# topk_ids_logical_to_physical() was never applied. OEPLB's placement swaps (which
# only change logical->physical mapping) were therefore ignored by routing -- load
# never rebalanced (imbalance rebounded every window) AND tokens hit relocated
# weights (silent output corruption). Mirror forward_deepep's call.
QWEN3_TOPK = """        topk_output = self.topk(
            hidden_states,
            router_logits,
            expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(
                layer_id=self.layer_id,
            ),
        )"""
QWEN3_CACHED_WEIGHTS = '''        # TODO mimic deepseek
        # Lazy initialization of expert weights cache to avoid slowing down load_weights
        if not hasattr(self, "routed_experts_weights_of_layer"):
            self.routed_experts_weights_of_layer = {
                layer_id: self.model.layers[layer_id].mlp.get_moe_weights()
                for layer_id in range(self.start_layer, self.end_layer)
                if isinstance(self.model.layers[layer_id].mlp, Qwen3MoeSparseMoeBlock)
            }
'''
QWEN3_LIVE_WEIGHTS = '''    @property
    def routed_experts_weights_of_layer(self):
        # FP8 postprocessing can replace parameter storage after load_weights.
        # Read the live expert tensors when the migration or EPLB caller needs them.
        return {
            layer_id: self.model.layers[layer_id].mlp.get_moe_weights()
            for layer_id in range(self.start_layer, self.end_layer)
            if isinstance(self.model.layers[layer_id].mlp, Qwen3MoeSparseMoeBlock)
        }
'''
patch("models/qwen3_moe.py", [
    ("expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(\n                layer_id=self.layer_id,\n            ),\n        )\n        final_hidden_states = self.experts(hidden_states, topk_output)",
     "        topk_output = self.topk(hidden_states, router_logits)",
     QWEN3_TOPK, "replace"),
    ("def routed_experts_weights_of_layer(self):", QWEN3_CACHED_WEIGHTS,
     QWEN3_LIVE_WEIGHTS, "replace"),
])

# ---- models/qwen2_moe.py: same root-cause fix for Qwen2-MoE (57B, EP power-law study) ----
# _forward_router_experts (the non-DeepEP path) called self.topk(hidden_states,
# router_logits) WITHOUT expert_location_dispatch_info -- identical bug class as
# qwen3_moe.forward_normal. Required for frozen placements (--init-expert-location)
# to affect routing on A100 with Qwen2-57B-A14B.
QWEN2_TOPK = """        # PB-OEPLB FIX: pass expert-location dispatch info so the non-DeepEP
        # (normal) path applies the logical->physical remap.
        topk_output = self.topk(
            hidden_states,
            router_logits,
            expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(
                layer_id=self.layer_id,
            ),
        )
        return self.experts(hidden_states, topk_output)"""
patch("models/qwen2_moe.py", [
    ("expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(\n                layer_id=self.layer_id,\n            ),\n        )\n        return self.experts(hidden_states, topk_output)",
     "        topk_output = self.topk(hidden_states, router_logits)\n        return self.experts(hidden_states, topk_output)",
     QWEN2_TOPK, "replace"),
])

for path, updated in updates.items():
    with open(path, "w") as output:
        output.write(updated)
    print(f"  wrote {path}")
print("PATCH_DONE")
