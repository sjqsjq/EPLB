import os
from dataclasses import dataclass
from importlib import import_module
from typing import Optional, Tuple


def _f(server_args, attr: str, env: str, default: float) -> float:
    """CLI flag if this SGLang registers it, else env var, else default."""
    v = getattr(server_args, attr, None)
    if v is not None and v != default:
        return float(v)
    return float(os.environ.get(env, default))


def _b(server_args, attr: str, env: str, default: bool) -> bool:
    v = getattr(server_args, attr, None)
    if v:
        return True
    return os.environ.get(env, '').lower() in ('1', 'true', 'yes', 'on')


@dataclass
class PBOEPLBConfig:
    enabled: bool = False

    # --- Core parameters ---
    threshold_ratio: float = 1.02
    max_swaps_per_layer: int = 64
    min_prefill_tokens: int = 256
    max_total_swap_layers: int = 94
    max_total_ops: int = 300
    min_swap_ops: int = 8
    always_record: bool = False
    sync_window: int = 8
    decay_factor: float = 0.5
    min_record_tokens: int = 32

    # --- Dead zone / sampling-bias aware decisions (opt-in) -------------------
    # Measured on this stack (paper appendix G): wall time is FLAT in the
    # imbalance ratio for r <= r_k, so pushing r below r_k buys nothing while
    # still paying the P2P blocking cost. r_k is 1.099 at EP=8, 1.032 at EP=4
    # and 1.093 for a different model at EP=8, i.e. it moves with the parallel
    # config but not with the model, and must be measured per config -- hence a
    # knob rather than a formula. 0.0 keeps the old behaviour.
    dead_zone_ratio: float = 0.0

    # The observed per-window ratio carries a positive sampling bias of
    # c/sqrt(N) where N is tokens-per-layer in the window: with few tokens the
    # per-GPU counts are noisy and max/mean is inflated even under perfectly
    # balanced routing. Empirically c is a function of ep_size only, stable to
    # <8% across four datasets (5.10 at ep=8, 2.62 at ep=4), and close to the
    # order-statistics estimate sqrt(2 G ln G) (5.77 / 3.33). Left uncorrected
    # this makes the balancer chase noise on heterogeneous workloads -- a
    # ShareGPT window with 128 tokens/layer reported r=1.355 against a true
    # ~1.10. 0 for bias_coeff means "derive it from ep_size" as 0.65*ep_size,
    # which is the window-level calibration (5.17 at ep=8, 2.66 at ep=4, each
    # within ~10% across four datasets).
    bias_correct: bool = False
    bias_coeff: float = 0.0
    # Correcting the THRESHOLD only protects the trigger. The swap plan is
    # built from the same noisy per-expert counts, so a window that clears the
    # corrected threshold on real imbalance can still produce a plan that
    # chases phantom skew. Require the estimate's noise to be small relative
    # to the margin we are acting on:  bias <= bias_gate * (r_corrected - thr).
    # This must be a RATIO, not an absolute bound: the bias scales with
    # ep_size (median 0.032 at ep=8 vs 0.018 at ep=4 on these workloads), so
    # an absolute cap of 0.02 blocks every window on 8 GPUs -- including the
    # ones with a real 3% of headroom. 0.5 means 'margin at least 2x noise'.
    # 0 disables.
    bias_gate: float = 0.0

    # Cap cumulative swap wall time at this fraction of elapsed serving time.
    # The headroom a balancer can win is beta*(r-r_k), a few percent on most
    # configs, so spending more than that on moving weights is a guaranteed net
    # loss. Two measured configs sat at swap/headroom of 1.26 and 1.09 and both
    # realised ~0 of their ceiling. 0.0 disables the guard.
    swap_budget_frac: float = 0.0

    # --- Adaptive window ---
    adaptive_window: bool = False
    # Adaptive decay: on a detected changepoint, zero the decay for one step to
    # clear stale old-domain history (§3.5). Requires adaptive_window=True.
    adaptive_decay: bool = False
    window_floor: int = 32
    window_shift_cos_threshold: float = 0.85
    window_stable_cos_threshold: float = 0.95
    window_shift_confirm_windows: int = 2
    window_stable_confirm_windows: int = 2

    # --- Adaptive window sensitivity calibration (opt-in, requires
    # adaptive_window=True). Measures the prefill:decode forward-pass ratio
    # during an initial calibration window and uses it to pick how
    # aggressively adaptive_window should react (see controller.py's
    # _apply_sensitivity_tier) -- NOT which sync_window value to use (empirically
    # validated: window choice itself doesn't correlate with this ratio, only
    # the overall achievable gain magnitude does). ---
    calibrate_adaptive_sensitivity: bool = False
    calibration_forwards: int = 256

    # --- Tuning parameters (env-var only, rarely changed) ---
    warmup_forwards: int = 10
    sample_interval: int = 1

    # One receive workspace per participating GPU during an IPC transaction.
    async_migration: bool = False
    migration_staging_mib: int = 1024

    # auto selects padded work only on recognized execution and routing paths.
    padding_mode: str = "auto"
    enable_aero: bool = False
    regular_window: int = 16
    recovery_window: int = 8
    # Explicitly opt in to a single B300 control. The entire config is
    # compared across EP workers before collecting routes or moving weights.
    experiment_variant: str = ""

    def __post_init__(self):
        if self.experiment_variant:
            windows = {"fixed16": 16, "fixed32": 32, "fixed64": 64,
                       "all16": 16, "immediate16": 16}
            if not self.enable_aero or self.experiment_variant not in windows:
                raise ValueError("Unknown AERO_EXPERIMENT_VARIANT or AERO disabled")
            self.regular_window = windows[self.experiment_variant]
        if not self.enable_aero:
            return
        if self.experiment_variant == "all16":
            self.always_record = True
        elif self.always_record:
            raise ValueError("AERO requires Prefill-only collection and padded rows")
        if self.padding_mode not in ("auto", "padded"):
            raise ValueError("AERO requires padded rows")
        if self.min_swap_ops < 1 or self.max_total_ops < 0 or self.min_record_tokens < 0:
            raise ValueError("Invalid AERO migration, search or recording limit")
        self.enabled = True
        self.padding_mode = "padded"
        self.async_migration = True
        self.sample_interval = 1

    @classmethod
    def from_server_args(cls, server_args):
        return cls(
            enabled=getattr(server_args, 'enable_pb_oeplb', False),
            enable_aero=getattr(server_args, 'enable_aero', False),
            experiment_variant=os.environ.get('AERO_EXPERIMENT_VARIANT', ''),
            regular_window=int(os.environ.get('AERO_REGULAR_WINDOW', 16)),
            recovery_window=int(os.environ.get('AERO_RECOVERY_WINDOW', 8)),
            padding_mode=(getattr(server_args, "pb_oeplb_padding_mode", None)
                          or os.environ.get("OEPLB_PADDING_MODE", "auto")),
            # Core (CLI → env-var fallback)
            threshold_ratio=getattr(server_args, 'pb_oeplb_threshold_ratio', 1.02),
            max_swaps_per_layer=getattr(server_args, 'pb_oeplb_max_swaps_per_layer', 64),
            min_prefill_tokens=getattr(server_args, 'pb_oeplb_min_prefill_tokens', 256),
            max_total_swap_layers=getattr(server_args, 'pb_oeplb_max_total_swap_layers', 94),
            max_total_ops=getattr(server_args, 'pb_oeplb_max_total_ops', 300),
            min_swap_ops=getattr(server_args, 'pb_oeplb_min_swap_ops', 8),
            always_record=getattr(server_args, 'pb_oeplb_always_record', False),
            sync_window=getattr(server_args, 'pb_oeplb_sync_window', 8),
            decay_factor=getattr(server_args, 'pb_oeplb_decay_factor', 0.5),
            min_record_tokens=getattr(server_args, 'pb_oeplb_min_record_tokens', 32),
            # Dead zone / sampling-bias aware decisions. CLI flag when the
            # running SGLang registers it, env var otherwise -- the vendored
            # SGLang tree in this repo is a different release from the one that
            # may be installed, so relying on an arg-parser patch would make
            # these knobs unreachable on one of them.
            dead_zone_ratio=_f(server_args, 'pb_oeplb_dead_zone_ratio', 'OEPLB_DEAD_ZONE_RATIO', 0.0),
            bias_correct=_b(server_args, 'pb_oeplb_bias_correct', 'OEPLB_BIAS_CORRECT', False),
            bias_coeff=_f(server_args, 'pb_oeplb_bias_coeff', 'OEPLB_BIAS_COEFF', 0.0),
            bias_gate=_f(server_args, 'pb_oeplb_bias_gate', 'OEPLB_BIAS_GATE', 0.0),
            swap_budget_frac=_f(server_args, 'pb_oeplb_swap_budget_frac', 'OEPLB_SWAP_BUDGET_FRAC', 0.0),
            # Adaptive window (CLI)
            adaptive_window=getattr(server_args, 'pb_oeplb_adaptive_window', False),
            adaptive_decay=_b(server_args, 'pb_oeplb_adaptive_decay', 'OEPLB_ADAPTIVE_DECAY', False),
            window_floor=getattr(server_args, 'pb_oeplb_window_floor', 32),
            window_shift_cos_threshold=getattr(server_args, 'pb_oeplb_window_shift_cos', 0.85),
            window_stable_cos_threshold=getattr(server_args, 'pb_oeplb_window_stable_cos', 0.95),
            window_shift_confirm_windows=getattr(server_args, 'pb_oeplb_window_shift_confirm', 1),
            window_stable_confirm_windows=getattr(server_args, 'pb_oeplb_window_stable_confirm', 2),
            # Adaptive window sensitivity calibration (CLI)
            calibrate_adaptive_sensitivity=getattr(server_args, 'pb_oeplb_calibrate_adaptive_sensitivity', False),
            calibration_forwards=getattr(server_args, 'pb_oeplb_calibration_forwards', 256),
            # Tuning (env-var only)
            warmup_forwards=int(os.environ.get('OEPLB_WARMUP_FORWARDS', 10)),
            sample_interval=int(os.environ.get('OEPLB_SAMPLE_INTERVAL', 1)),
            async_migration=_b(server_args, 'pb_oeplb_async_migration',
                               'OEPLB_ASYNC_MIGRATION', False),
            migration_staging_mib=(
                int(os.environ.get('OEPLB_MIGRATION_STAGING_MIB', 1024))
                if getattr(server_args, 'pb_oeplb_migration_staging_mib', None) is None
                else server_args.pb_oeplb_migration_staging_mib
            ),
        )


def resolve_padding_alignment(cfg: PBOEPLBConfig, model_runner) -> Tuple[str, Optional[int], bool]:
    """Return the work source, fixed tile (if any), and whether routes are replicated."""
    if cfg.padding_mode not in ("auto", "raw", "padded"):
        raise ValueError(f"Unknown PB-OEPLB padding mode: {cfg.padding_mode!r}")
    raw = ("raw", None, False)
    if cfg.padding_mode == "raw":
        return raw

    import torch

    args = model_runner.server_args
    model = getattr(model_runner, "model_config", None)
    quantization = getattr(model, "quantization", None)
    hf = getattr(model, "hf_config", None)
    ep = getattr(args, "ep_size", 1)
    dp = getattr(args, "dp_size", 1)
    a2a = getattr(args, "moe_a2a_backend", None)
    runner = getattr(args, "moe_runner_backend", None)
    mode = getattr(args, "deepep_mode", None)
    architecture = getattr(hf, "model_type", None)
    # The chunk reducer owns exactly one EP group. Two-batch overlap can run
    # multiple differently shaped expert GEMMs inside a single sampled forward.
    if (getattr(model_runner, "device", None) != "cuda" or torch.version.hip is not None
            or architecture not in ("qwen3_moe", "deepseek_v3")
            or getattr(args, "model_impl", "auto") not in ("auto", "sglang")
            or quantization not in (None, "fp8") or getattr(args, "kt_weight_path", None)):
        reason = "requires a supported CUDA Qwen3 MoE or DeepSeek-V3 execution path"
    elif architecture == "deepseek_v3" and not (
        cfg.enable_aero and ep == 8 and dp == 8 and a2a == "deepep"
        and mode == "normal" and runner == "deep_gemm" and quantization == "fp8"
        and getattr(args, "disable_shared_experts_fusion", False)
        and not getattr(args, "enable_single_batch_overlap", False)
        and getattr(args, "disable_cuda_graph", False)
        and getattr(args, "ep_dispatch_algorithm", None) == "static"
        and not getattr(args, "ep_num_redundant_experts", 0)
        and not getattr(args, "enable_eplb", False)
        and all(getattr(hf, key, None) == expected for key, expected in {
            "num_hidden_layers": 61, "first_k_dense_replace": 3, "moe_layer_freq": 1,
            "n_routed_experts": 256, "n_shared_experts": 1, "num_experts_per_tok": 8,
            "hidden_size": 7168, "moe_intermediate_size": 2048,
        }.items())
    ):
        reason = ("DeepSeek-V3 requires the official FP8 61-layer checkpoint, AERO "
                  "TP=EP=DP=8, DeepEP normal + deep_gemm, --disable-shared-experts-fusion "
                  "and --disable-cuda-graph, static dispatch, no replicas or batch overlap")
    elif (ep <= 1 or getattr(args, "tp_size", None) != ep
          or getattr(args, "pp_size", 1) != 1 or getattr(args, "moe_dp_size", 1) != 1
          or getattr(args, "attn_cp_size", 1) != 1
          or getattr(args, "enable_two_batch_overlap", False)
          or getattr(args, "enable_pdmux", False) or getattr(args, "elastic_ep_backend", None)
          or getattr(args, "speculative_algorithm", None)):
        reason = "requires one TP=EP group and one expert invocation per layer per forward"
    elif a2a == "deepep" and (
        runner == "deep_gemm" or (runner == "auto" and quantization == "fp8")
    ):
        # Fp8MoEMethod.create_moe_runner in both supported SGLang releases
        # selects DeepGEMM for auto + DeepEP when JIT DeepGEMM is enabled.
        # The normal dispatcher below reads that same flag to choose its tile.
        if dp != ep or not getattr(args, "enable_dp_attention", False):
            reason = "DeepEP histogram reduction requires one DP-attention shard per EP rank"
        elif os.environ.get("SGLANG_SCHEDULER_SKIP_ALL_GATHER", "").lower() in (
            "true", "1", "yes", "y"
        ):
            reason = "DeepEP sampling requires the scheduler's common prefill/decode phase"
        elif mode != "normal" and not (mode == "auto" and not cfg.always_record):
            reason = "the masked low-latency DeepGEMM path has no normal-dispatch row alignment"
        else:
            try:
                from sglang.srt.layers.moe.token_dispatcher.deepep import normal_expert_alignment
            except ImportError:
                reason = "installed DeepEP dispatcher does not expose its normal row alignment"
            else:
                block_size = normal_expert_alignment()
                if block_size > 1:
                    return "fixed", block_size, False
                reason = "contiguous grouped DeepGEMM alignment is disabled on this worker"
    elif a2a == "none" and runner in ("triton", "auto") and dp == 1:
        # The unquantized and FP8 native CUDA methods both select Triton for
        # auto + standard dispatch after ServerArgs' platform overrides.
        # Qwen3's LayerCommunicator gathers FULL hidden states before routing
        # in this configuration. Every rank observes the same physical routes.
        for module_name in (
            "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe",
            "sglang.srt.layers.moe.fused_moe_triton.fused_moe",  # SGLang 0.5.6.post2
        ):
            try:
                module = import_module(module_name)
            except ImportError:
                continue
            if callable(getattr(module, "record_oeplb_triton_block", None)):
                return "dynamic", None, True
        reason = "installed Triton runner does not report its selected BLOCK_SIZE_M"
    else:
        reason = f"unrecognized routing/runner combination: a2a={a2a}, runner={runner}, dp={dp}"
    if cfg.padding_mode == "padded":
        raise ValueError(f"Cannot enable PB-OEPLB padded work: {reason}")
    return raw
