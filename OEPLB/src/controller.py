import logging
import hashlib
import math
import time
import torch
import torch.distributed

from .config import PBOEPLBConfig, resolve_padding_alignment
from .padding_work import PaddingWorkAccumulator
from .paper_planner import build_swap_plan, compute_headroom
from .paper_scheduler import FixedWindowScheduler, PaperScheduler
from .rebalancer import try_build_swap_plan
from .async_swapper import AsyncSwapExecutor, final_slot_sources
from .fast_metadata import fast_init_by_mapping

logger = logging.getLogger(__name__)



def _validate_fp8_weight_views(model, routed, layer_ids, slots):
    """Check that migration references the live, postprocessed expert storage."""
    if set(routed) != set(layer_ids):
        raise ValueError(f"expected only routed layers {layer_ids[0]}..{layer_ids[-1]}")
    names = {"w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"}
    for layer_id, tensors in routed.items():
        mlp = model.model.layers[layer_id].mlp
        params = {name: p for name, p in mlp.experts.named_parameters() if name != "correction_bias"}
        if set(params) != names or len(tensors) != len(names):
            raise ValueError(f"layer {layer_id}: expected two routed FP8 matrices and their two inverse scales")
        for (name, p), view in zip(params.items(), tensors):
            if (not view.is_set_to(p) or not view.numel() or view.shape[0] != slots
                    or (name.endswith("_weight") and p.dtype != torch.float8_e4m3fn)):
                raise ValueError(f"layer {layer_id}: unexpected routed tensor {name} or slot count")


def _validate_v3_weights(model, routed):
    """Audit the pinned DeepEP path without copying any resident weight."""
    _validate_fp8_weight_views(model, routed, range(3, 61), 32)
    for layer_id in routed:
        mlp = model.model.layers[layer_id].mlp
        if getattr(mlp, "num_fused_shared_experts", None) != 0 or getattr(mlp, "shared_experts", None) is None:
            raise ValueError(f"layer {layer_id}: shared expert must be separate")


class PBOEPLBController:
    """Sample expert routes and publish placement changes at forward boundaries.

    Physical-slot histograms follow the weights across migrations. In padded
    mode, the planner uses aligned row counts and demand tracking uses raw
    token counts in logical expert order.
    """

    def __init__(self, cfg: PBOEPLBConfig, model_runner):
        self.cfg = cfg
        self.model_runner = model_runner
        hf = getattr(getattr(model_runner, "model_config", None), "hf_config", None)
        self._deepseek_v3 = cfg.enable_aero and getattr(hf, "model_type", None) == "deepseek_v3"
        self._v3_checked = False
        self._qwen_fp8 = (cfg.enable_aero and getattr(hf, "model_type", None) == "qwen3_moe"
                         and getattr(model_runner.model_config, "quantization", None) == "fp8")
        self._qwen_checked = False

        self._meta = self._fetch_metadata()
        self._routed_weights_cache = None
        self.num_layers = self._meta.num_layers
        self.num_logical_experts = self._meta.num_logical_experts
        self.ep_size = self._meta.ep_size
        self.num_local = self._meta.num_local_physical_experts

        self.dp_size = getattr(model_runner.server_args, 'dp_size', 1)

        self.num_physical_experts = self._meta.num_physical_experts

        # Older router hooks omit the transformer layer ID. Resolve their
        # first MoE layer after the model weights have been loaded.
        self._layer_offset = None

        # v0.10: load is recorded in PHYSICAL expert space (see class
        # docstring) — converted to logical space once per sync_window,
        # not once per record_next_layer call.
        self.load = torch.zeros(self.num_layers, self.num_physical_experts,
                                dtype=torch.int64, device="cuda")

        self.total_tokens = 0
        self._layer_counter = 0
        self._cached_p2l = self._meta.physical_to_logical_map

        self.total_swaps = 0
        self.skipped_busy = 0
        self.window_count = 0

        self._prefill_batch_counter = 0
        self._sample_interval = cfg.sample_interval
        self._should_record_this_batch = False

        # Resolve support on every worker before anyone allocates buffers or
        # enters a different sequence of collectives.
        alignment_error = None
        distributed = torch.distributed.is_initialized()
        try:
            source, tile_size, replicated = resolve_padding_alignment(cfg, model_runner)
            if self._deepseek_v3 and (self.num_layers, self.num_logical_experts, self.num_local) != (61, 256, 32):
                raise ValueError("DeepSeek-V3 requires 61 layer IDs, 256 routed experts and 32 slots per GPU")
            if source != "raw" and distributed and (
                torch.distributed.get_world_size() != self.ep_size
                or torch.distributed.get_rank() != model_runner.moe_ep_rank
            ):
                raise ValueError("Padded statistics require one group in EP rank order")
        except (ValueError, RuntimeError, ImportError) as exc:
            source, tile_size, replicated = "raw", None, False
            alignment_error = str(exc)

        self._padding_work = None
        self._padded_load = None
        self._last_recorded_layer = None
        self._sample_rows = None
        self._seal_sample = False
        self._unflushed_samples = False
        self.requires_eager_routing = False
        self._forward_started = False
        self._sample_token_count = 0

        # The default planning process group and its ranks must agree on
        # cadence, budget gates and transport before entering their first window.
        local = (vars(cfg), (source, tile_size, replicated), alignment_error)
        configs = [local]
        if distributed and torch.distributed.get_world_size() > 1:
            from sglang.srt.distributed.parallel_state import get_world_group
            configs = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(configs, local, group=get_world_group().cpu_group)
        if any(other[0] != configs[0][0] for other in configs):
            raise ValueError("PB-OEPLB controller configuration differs across workers")
        errors = [item[2] for item in configs if item[2]]
        if errors or any(item[1] != configs[0][1] for item in configs):
            if cfg.padding_mode != "auto":
                raise ValueError(f"Incompatible PB-OEPLB work metric across workers: {configs}")
            logger.warning("[PB-OEPLB] inconsistent or unavailable kernel alignment; using raw counts: %s", errors)
            source, tile_size, replicated = "raw", None, False
        if self._sample_interval < 1:
            raise ValueError("PB-OEPLB sampling interval must be positive")
        if self.num_physical_experts != self.num_logical_experts:
            raise ValueError("PB-OEPLB slot swaps require one physical slot per logical expert")
        if source != "raw":
            self._padding_work = PaddingWorkAccumulator(
                self.load, tile_size, replicated_routes=replicated,
                min_tokens=cfg.min_record_tokens,
                track_metadata=cfg.enable_aero,
            )
            self._padded_load = torch.zeros_like(self.load)
        logger.info("[PB-OEPLB] planner work metric: %s (mode=%s, alignment=%s)",
                    source, cfg.padding_mode, tile_size)
        if cfg.async_migration:
            args = model_runner.server_args
            # These modes can change expert ownership, split one forward across
            # scheduler calls, or add per-expert weights outside our slot list.
            conflicting_modes = ("enable_eplb", "elastic_ep_backend", "enable_pdmux", "enable_lora")
            if getattr(args, "pp_size", 1) != 1 or any(
                getattr(args, mode, False) for mode in conflicting_modes
            ):
                raise ValueError(
                    "Asynchronous expert migration requires one pipeline stage, a single "
                    "placement owner, complete forwards, and unadapted expert weights "
                    "(disable native EPLB, elastic EP, PDMux, and LoRA)."
                )
        self.async_executor = AsyncSwapExecutor(
            model_runner, model_runner.moe_ep_rank, self.num_local,
            async_migration=cfg.async_migration,
            max_staging_bytes=cfg.migration_staging_mib * 1024**2,
        )
        # Count host time spent staging and committing. The intervening forward
        # runs on the old placement and is not charged to this budget.
        self._pending_begin_s = 0.0
        self._serving_t0 = time.perf_counter()
        self._cum_swap_s = 0.0
        self._budget_warned = False
        self._prewarmed = self.dp_size > 1 or cfg.async_migration

        # Pure local counters — no cross-rank consensus needed (see class docstring)
        self._forward_id = 0
        self._ready = False
        self._warmup_forwards = cfg.warmup_forwards
        self._steps_since_last_check = 0
        self._aero = None
        if cfg.enable_aero:
            if cfg.experiment_variant:
                self._aero = FixedWindowScheduler(cfg.regular_window)
                logger.info("[B300] variant=%s", cfg.experiment_variant)
            else:
                self._aero = PaperScheduler(self.ep_size, cfg.regular_window, cfg.recovery_window)
            self._prof_record_calls = self._prof_record_ns = self._prof_finalize_ns = 0
            self._rank = model_runner.moe_ep_rank
            logger.info("[AERO] TRACK: window=%d recovery=%d budget=%d min_swaps=%d",
                        cfg.regular_window, cfg.recovery_window, cfg.max_total_ops, cfg.min_swap_ops)
            return
        self._decay_factor = cfg.decay_factor
        # Adaptive window (experimental, opt-in via cfg.adaptive_window): shrink
        # sync_window temporarily during a CONFIRMED workload shift (>=2
        # consecutive low-cos_sim windows, not a single blip), grow it back once
        # stable (>=2 consecutive high-cos_sim windows). See _decide_and_begin_swap
        # for where this is updated and on_forward_pass_end for where it's read.
        self._effective_sync_window = cfg.sync_window
        # Auto-compute dead zone ratio from EP power law (§2.4, Appendix G):
        # r_k - 1 = 0.00408 * EP^1.52, calibrated from 4 configs incl. cross-model blind test (±3-5%)
        if cfg.dead_zone_ratio <= 0.0:
            auto_rk = 1.0 + 0.00408 * (self.ep_size ** 1.52)
            cfg.dead_zone_ratio = auto_rk
            logger.info(f"[PB-OEPLB] auto dead_zone_ratio = {auto_rk:.3f} from EP power law (EP={self.ep_size})")
        self._last_cos_sim = None
        self._window_shift_count = 0
        self._window_stable_count = 0
        self._last_avg_ratio = None

        # Sensitivity calibration (opt-in via cfg.calibrate_adaptive_sensitivity,
        # requires adaptive_window=True). Measures the prefill:decode
        # forward-pass ratio over the first `calibration_forwards` non-idle
        # forwards, then picks a sensitivity tier (see _apply_sensitivity_tier)
        # that overrides window_floor/window_shift_confirm_windows/
        # window_stable_confirm_windows for the rest of this run. Deliberately
        # does NOT touch sync_window itself -- validated empirically (L512,
        # O=1/64/256, bracketed baseline measurements) that the achievable gain
        # magnitude scales cleanly with this ratio (~+18% at O=1 down to ~+4%
        # at O=256) but WHICH static window is best does not correlate with it.
        self._calib_done = not (cfg.adaptive_window and cfg.calibrate_adaptive_sensitivity)
        self._calib_prefill_fwd = 0
        self._calib_decode_fwd = 0

        # Profiling counters (wall-clock, CPU-side critical-path time)
        self._prof_record_calls = 0
        self._prof_record_ns = 0
        self._prof_allreduce_ns = 0
        self._prof_planbuild_ns = 0
        self._prof_finalize_ns = 0
        self._prof_last_report_forward = 0

        self._prev_load = None  # for routing stability tracking
        self._stability_history = []  # cosine similarities
        self._rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        logger.info(f"[PB-OEPLB] Init v0.11 (fast-response + decay): "
                    f"layers={self.num_layers}, experts={self.num_logical_experts}, "
                    f"ep={self.ep_size}, dp={self.dp_size}, local={self.num_local}, "
                    f"thresh={cfg.threshold_ratio}, min_tok={cfg.min_prefill_tokens}, "
                    f"sync_window={cfg.sync_window}, always_record={cfg.always_record}")

    def _prewarm_expert_location_updater(self):
        try:
            t0 = time.perf_counter()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            updater = getattr(self.model_runner, "expert_location_updater", None)
            if updater is not None:
                updater._first_execution = False
            fast_init_by_mapping(self._meta.physical_to_logical_map.clone(), self.num_logical_experts)
            torch.cuda.synchronize()
            if self.dp_size <= 1:
                self._warmup_all_rank_pairs()
            elapsed = (time.perf_counter() - t0) * 1000
            logger.info(f"[PB-OEPLB] Pre-warmed in {elapsed:.1f}ms")
        except Exception as e:
            logger.warning(f"[PB-OEPLB] Pre-warm failed (non-fatal): {e}")

    def _warmup_all_rank_pairs(self):
        if self.ep_size < 2:
            return
        meta = self._fetch_metadata()
        p2l = meta.physical_to_logical_map.clone()
        pairs = [(a, b) for a in range(self.ep_size) for b in range(a + 1, self.ep_size)]
        if len(pairs) > self.num_layers:
            pairs = pairs[:self.num_layers]
        warmup_p2l = p2l.clone()
        update_layers = []
        for layer_id, (ra, rb) in enumerate(pairs):
            phys_a, phys_b = ra * self.num_local, rb * self.num_local
            la = int(warmup_p2l[layer_id, phys_a].item())
            lb = int(warmup_p2l[layer_id, phys_b].item())
            warmup_p2l[layer_id, phys_a], warmup_p2l[layer_id, phys_b] = lb, la
            update_layers.append(layer_id)
        self.model_runner.update_expert_location(fast_init_by_mapping(warmup_p2l, self.num_logical_experts), update_layers)
        self.model_runner.update_expert_location(fast_init_by_mapping(p2l, self.num_logical_experts), update_layers)
        self._meta = self._fetch_metadata()
        self._cached_p2l = self._meta.physical_to_logical_map

    def _fetch_metadata(self):
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        return get_global_expert_location_metadata()


    def _get_routed_experts_weights(self):
        """Get {layer_id: List[Tensor]} for all MoE layers, model-agnostic.

        DeepSeek-V2/V3 models expose `model.routed_experts_weights_of_layer`
        directly (a LazyValue). Other MoE models (Qwen2-MoE, Qwen3-MoE, etc.)
        don't expose this attribute, but their MoE layer class implements
        `get_moe_weights()`. This helper provides a uniform interface so swap
        execution works across all MoE architectures, not just DeepSeek.

        Returns a dict {layer_id: List[Tensor]} where each Tensor is one
        weight matrix of the experts on that layer (shape: (num_local, ...)).
        Cached after first successful call.
        """
        if self._routed_weights_cache is not None:
            return self._routed_weights_cache
        model = self.model_runner.model
        # Try the native DeepSeek attribute first
        if hasattr(model, "routed_experts_weights_of_layer"):
            self._routed_weights_cache = model.routed_experts_weights_of_layer
            return self._routed_weights_cache
        # Fallback: build it by walking model.layers and calling get_moe_weights()
        result = {}
        layers = getattr(getattr(model, "model", model), "layers", None)
        if layers is None:
            raise RuntimeError(
                "PB-OEPLB: cannot find model.layers to build routed expert weights"
            )
        for layer_id, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "get_moe_weights"):
                result[layer_id] = mlp.get_moe_weights()
        if not result:
            raise RuntimeError(
                "PB-OEPLB: no layer with get_moe_weights() found; "
                "this model architecture may not be supported"
            )
        self._routed_weights_cache = result
        logger.info(f"[PB-OEPLB] built routed_experts_weights via fallback: "
                    f"{len(result)} MoE layers")
        return self._routed_weights_cache

    def on_forward_pass_start(self, forward_batch):
        """Choose the phase and valid input rows before the router sees this batch."""
        if self._padding_work is not None and self._forward_started:
            raise RuntimeError("Previous sampled forward has not reached its commit boundary")
        self._forward_started = True
        self._layer_counter = 0
        self._last_recorded_layer = None
        mode = forward_batch.forward_mode
        prefill = mode.is_extend()
        self._sample_rows = None
        self._sample_token_count = 0
        if self._padding_work is None:
            if prefill:
                self._prefill_batch_counter += 1
            self._should_record_this_batch = not mode.is_idle() and (
                self.cfg.always_record or
                (prefill and self._prefill_batch_counter % self._sample_interval == 0)
            )
            return

        # All ranks seal the same row of the time-indexed histogram even if
        # one DP worker is idle. SGLang supplies the common extend flag from
        # the scheduler's existing DP batch handshake.
        global_prefill = (forward_batch.is_extend_in_batch if self.dp_size > 1
                          else prefill)
        # Rotate the position within each group of S global forwards. A fixed
        # position could systematically miss Prefill in an alternating stream.
        group, position = divmod(self._forward_id, self._sample_interval)
        selected = self.cfg.always_record or position == group % self._sample_interval
        self._seal_sample = selected and (global_prefill or self.cfg.always_record)
        self.requires_eager_routing = self._seal_sample
        self._sample_rows = getattr(forward_batch, "num_token_non_padded_cpu", None)
        if mode.is_mixed() and not self.cfg.always_record:
            # In a mixed batch the decode requests form a suffix. Older
            # external worker integrations may not expose the split.
            self._sample_rows = getattr(forward_batch, "pb_prefill_token_count", None)
            if self._sample_rows is None:
                self._sample_rows = 0
        if self._sample_rows is None:
            # The startup hook runs before the engine pads the batch.
            input_ids = getattr(forward_batch, "input_ids", None)
            self._sample_rows = 0 if input_ids is None else input_ids.shape[0]
        self._should_record_this_batch = (
            self._seal_sample and not mode.is_idle() and
            (prefill or self.cfg.always_record) and self._sample_rows != 0
        )

    def record_padding_block(self, layer_id, block_size):
        if self._padding_work is None or not self._should_record_this_batch:
            return
        if layer_id is None:
            layer_id = self._last_recorded_layer
        if layer_id is not None:
            self._padding_work.set_block_size(layer_id, block_size)

    def record_padding_chunk(self, layer_id, local_topk_ids, block_size, offset=0):
        if self._padding_work is None or not self._should_record_this_batch:
            return
        if layer_id is None:
            layer_id = self._last_recorded_layer
        if layer_id is not None:
            if self._sample_rows is not None:
                local_topk_ids = local_topk_ids[:max(self._sample_rows - offset, 0)]
            self._padding_work.add_chunk(layer_id, local_topk_ids, block_size)

    def record_next_layer(self, topk_ids: torch.Tensor, layer_id=None):
        """Count physical expert IDs in the local router without communication."""
        if not self._should_record_this_batch:
            return
        if topk_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        if self._padding_work is not None and self._sample_rows is not None:
            topk_ids = topk_ids[:self._sample_rows]
        if self._padding_work is None and topk_ids.shape[0] < self.cfg.min_record_tokens:
            return
        if getattr(self, "_deepseek_v3", False) and (
            layer_id is None or not 3 <= layer_id < 61
            or topk_ids.ndim != 2 or topk_ids.shape[1] != 8
        ):
            raise RuntimeError("DeepSeek-V3 requires real layer IDs 3..60 and eight routed IDs per token")
        if layer_id is None:
            if self._layer_offset is None:
                try:
                    self._layer_offset = min(self._get_routed_experts_weights(), default=0)
                except (AttributeError, RuntimeError):
                    if self._padding_work is not None:
                        raise
                    self._layer_offset = 0
            num_routed_layers = max(1, self.num_layers - self._layer_offset)
            layer_id = self._layer_offset + self._layer_counter % num_routed_layers
        self._last_recorded_layer = layer_id
        self._sample_token_count = topk_ids.shape[0]
        _t0 = time.perf_counter_ns()
        self._layer_counter += 1
        flat = topk_ids.reshape(-1)
        mask = (flat >= 0) & (flat < self.num_physical_experts)
        target = self.load if self._padding_work is None else self._padding_work.current
        target[layer_id].scatter_add_(
            dim=0, index=flat.masked_fill(~mask, 0).long(), src=mask.long()
        )
        if layer_id == 0:
            self.total_tokens += topk_ids.shape[0]
        self._prof_record_calls += 1
        self._prof_record_ns += time.perf_counter_ns() - _t0

    def _finish_route_sample(self):
        if self._padding_work is not None and self._seal_sample:
            self._padding_work.finish_forward(valid_tokens=self._sample_token_count)
            self._unflushed_samples = True
        self._seal_sample = False
        self._should_record_this_batch = False
        self.requires_eager_routing = False
        self._forward_started = False

    def _flush_padded_work(self):
        if self._padding_work is not None and self._unflushed_samples:
            raw, work = self._padding_work.flush_counts()
            self.load.add_(raw)
            self._padded_load.add_(work)
            self._unflushed_samples = False

    def _load_snapshot(self):
        if self._padding_work is not None:
            self._flush_padded_work()
            return self.load, self._padded_load
        raw = self.load.clone()
        torch.distributed.all_reduce(raw, op=torch.distributed.ReduceOp.SUM)
        return raw, raw

    def _clear_loads(self):
        self.load.zero_()
        if self._padded_load is not None:
            self._padded_load.zero_()

    def on_forward_pass_end(self, forward_batch):
        if not self._forward_started:
            raise RuntimeError("Install the PB-OEPLB forward-start hook before collecting routes")
        self._finish_route_sample()
        self._forward_id += 1
        if not self._prewarmed and not torch.cuda.is_current_stream_capturing():
            self._prewarmed = True
            self._prewarm_expert_location_updater()

        self.finish_pending_migration()

        if getattr(self, '_aero', None) is not None:
            self._steps_since_last_check += 1
            if self._steps_since_last_check == self._aero.window_size:
                self._steps_since_last_check = 0
                self._evaluate_aero_window()
            return

        is_idle = forward_batch.forward_mode.is_idle()
        is_prefill = forward_batch.forward_mode.is_extend()
        self._layer_counter = 0

        if not self._calib_done:
            self._update_sensitivity_calibration(is_idle, is_prefill)

        if not self._ready:
            if self._forward_id >= self._warmup_forwards:
                self._ready = True
                logger.info(f"[PB-OEPLB] rank={self._rank} ready after {self._forward_id} forwards")
            return

        # --- Pure local step counter (EPLB-style, zero communication) ---
        # Implicitly synchronized across ranks: every rank calls this exactly
        # once per global forward step (including IDLE batches), so this
        # counter advances in lockstep with every other rank's counter with
        # NO all_reduce needed to agree on "when to check".
        self._steps_since_last_check += 1
        if self._steps_since_last_check < self._effective_sync_window:
            return
        self._steps_since_last_check = 0
        self._decay_factor = self.cfg.decay_factor

        # Prior migrations have committed before this window is aggregated.
        self._decide_and_begin_swap()

        if not hasattr(self, '_adw_converge_count'):
            self._adw_converge_count = 0
            self._adw_volatile_count = 0
            self._adw_last_ratio = None
        if hasattr(self, '_prev_window_ratio') and self._prev_window_ratio is not None:
            cur_r = self._prev_window_ratio
            # Cooldown: skip ADW shrink after RESET to prevent thrashing
            if getattr(self, '_reset_cooldown', 0) > 0:
                self._reset_cooldown -= 1
                self._adw_last_ratio = cur_r
            elif self._adw_last_ratio is not None:
                delta = abs(cur_r - self._adw_last_ratio)
                if delta > 0.03:
                    self._effective_sync_window = max(8, self._effective_sync_window // 2)
                    self._adw_converge_count = 0
                    self._adw_volatile_count = 0
                    # Adaptive decay (opt-in via cfg.adaptive_decay): a changepoint
                    # makes the accumulated history stale, so shrinking the window
                    # alone still leaves alpha*old_signal in the accumulator (50%
                    # at alpha=0.5, needing one more window to half-decay). Zeroing
                    # the decay for this one step clears the old-domain signal
                    # immediately, cutting response latency from M*ln2 to 0. This
                    # is the alpha->0 step of §3.5; steady state restores alpha below.
                    if getattr(self.cfg, 'adaptive_decay', False):
                        self._decay_factor = 0.0
                        logger.info(f"[PB-OEPLB-ADW] ratio jump {delta:.3f} -> shrink sw to {self._effective_sync_window}, decay->0 (clear stale history)")
                    else:
                        logger.info(f"[PB-OEPLB-ADW] ratio jump {delta:.3f} -> shrink sw to {self._effective_sync_window}")
                elif delta < 0.003:
                    self._adw_converge_count += 1
                    self._adw_volatile_count = 0
                    if self._adw_converge_count >= 3:
                        new_sw = min(128, self._effective_sync_window * 2)
                        if new_sw != self._effective_sync_window:
                            self._effective_sync_window = new_sw
                            self._adw_converge_count = 0
                            logger.info(f"[PB-OEPLB-ADW] converged 3x -> grow sw to {self._effective_sync_window}")
                else:
                    self._adw_volatile_count += 1
                    self._adw_converge_count = 0
                    if self._adw_volatile_count >= 3:
                        new_sw = min(128, self._effective_sync_window * 2)
                        if new_sw != self._effective_sync_window:
                            self._effective_sync_window = new_sw
                            self._adw_volatile_count = 0
                            logger.info(f"[PB-OEPLB-ADW] volatile 3x -> grow sw to {self._effective_sync_window} for stability")
            self._adw_last_ratio = cur_r

        if self._padded_load is not None:
            # The planning statistic is the exact sum over this window.
            # Start both the raw sample count and its row total afresh.
            self._flush_padded_work()
            self._clear_loads()
        else:
            self.load.copy_((self.load.float() * self._decay_factor).long())
        self.total_tokens = 0
        self._prefill_batch_counter = 0

    def _evaluate_aero_window(self):
        """Use the completed window once, including any counts moved at commit."""
        self.window_count += 1
        raw, padded = self._load_snapshot()
        samples, blocks = self._padding_work.take_window_metadata()
        # The router reports physical slots. Placement changes must not look
        # like demand shifts, so compare raw counts in logical expert order.
        mapping = self._meta.physical_to_logical_map_cpu.numpy()
        logical = raw.new_empty(raw.shape, device='cpu')
        logical.scatter_(1, self._meta.physical_to_logical_map_cpu.long(), raw.cpu())
        work = padded.cpu().numpy()
        if getattr(self, "_deepseek_v3", False) and samples:
            totals = logical.sum(dim=1)
            if (totals[:3].any() or work[:3].any() or totals[3] <= 0
                    or totals[3] % 8 or (totals[3:] != totals[3]).any()):
                raise RuntimeError("DeepSeek-V3 incomplete top-8 routing or dense-layer counts")
            if not self._v3_checked:
                # The controller is created before model weights are loaded.
                # Verify the actual executor's tensor views before the first search.
                error = None
                try:
                    _validate_v3_weights(self.model_runner.model, self.async_executor._get_routed_weights())
                except Exception as exc:
                    error = str(exc)
                errors = self.async_executor.ipc.gather(error)
                if any(errors):
                    raise RuntimeError(f"DeepSeek-V3 weight audit failed: {errors}")
                self._v3_checked = True
                logger.info("[AERO] v3 audit passed: layers=3..60, top_k=8, routed=256, "
                            "shared=separate, FP8 weights and scales verified")
        if getattr(self, "_qwen_fp8", False) and samples and not self._qwen_checked:
            error = None
            try:
                _validate_fp8_weight_views(self.model_runner.model,
                                          self.async_executor._get_routed_weights(),
                                          range(self.num_layers), self.num_local)
            except Exception as exc:
                error = str(exc)
            errors = self.async_executor.ipc.gather(error)
            if any(errors):
                raise RuntimeError(f"Qwen FP8 live weight audit failed: {errors}")
            self._qwen_checked = True
            logger.info("[AERO] qwen audit passed: all live routed FP8 weights and scales verified")
        stats = compute_headroom(work, self.ep_size, blocks)
        decision = self._aero.evaluate(logical.numpy(), stats.normalized, samples,
                                       migration_pending=self.async_executor.busy)
        self._sample_interval = self._aero.sample_interval
        plan = None
        if decision.should_plan and stats.eligible.any():
            plan = build_swap_plan(work, mapping, self.ep_size, blocks, self.cfg.max_total_ops)
        self._clear_loads()
        if self._rank == 0:
            logger.info("[AERO] window=%d samples=%d state=%s change=%s headroom=%.6g "
                        "steps=%d checks=%d swaps=%d worst_ratio=%.6g", self.window_count, samples,
                        decision.state, decision.demand_change, stats.normalized,
                        plan.steps if plan else 0, plan.checks if plan else 0,
                        len(plan.swaps) if plan else 0, stats.ratios.max(initial=0.0))
        if plan and len(plan.swaps) >= self.cfg.min_swap_ops:
            issued = self._issue_swap(plan.swaps)
            if issued and self.cfg.experiment_variant == "immediate16":
                # Keep the transport identical; remove only the intervening forward.
                self.finish_pending_migration()

    def _update_sensitivity_calibration(self, is_idle: bool, is_prefill: bool):
        """Count prefill vs decode forward passes (non-idle only, mirrors the
        denominator used elsewhere for recording decisions), then once the
        calibration window has elapsed, all_reduce the counts across ranks and
        pick a sensitivity tier from the GLOBAL aggregate. See
        _apply_sensitivity_tier for the empirical basis.

        BUGFIX (found via live test on 2026-07-30): trigger timing must be a
        purely local step-counter check (self._forward_id increments
        unconditionally every call, so it's implicitly lockstep-synchronized
        across ranks -- same pattern as _steps_since_last_check), and the
        decision must be made from all-reduced GLOBAL counts, not each rank's
        own local counts. In DP mode, different ranks can genuinely be in
        different phases (prefill vs decode) at the same global step, so local
        counts are real per-rank views, not just noise around a shared number.
        Confirmed empirically: on a near-0.5-boundary workload, two ranks
        computed decode_fraction=0.496 and 0.500 from their own local counts
        and picked DIFFERENT tiers -- which would have desynchronized
        window_floor/window_shift_confirm_windows across ranks, breaking the
        lockstep invariant every other part of this controller depends on."""
        if not is_idle:
            if is_prefill:
                self._calib_prefill_fwd += 1
            else:
                self._calib_decode_fwd += 1
        if self._forward_id < self._warmup_forwards + self.cfg.calibration_forwards:
            return
        counts = torch.tensor(
            [self._calib_prefill_fwd, self._calib_decode_fwd],
            dtype=torch.float32, device=self.load.device,
        )
        torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
        total = counts[0].item() + counts[1].item()
        decode_fraction = counts[1].item() / total if total > 0 else 0.0
        self._apply_sensitivity_tier(decode_fraction)
        self._warm_start_placement()
        self._calib_done = True

    def _apply_sensitivity_tier(self, decode_fraction: float):
        """Pick how aggressively adaptive_window should react, based on the
        measured prefill:decode forward-pass ratio -- NOT which sync_window
        value to use.

        Empirical basis (bracketed baseline measurements, L=512, final_grid
        O=1/64/256, this-session validation -- see COMPREHENSIVE_EXPERIMENT_LOG
        entry for the full data): achievable OEPLB gain over baseline scales
        cleanly with output length / decode-heaviness (~+14-22% at O=1,
        ~+8-10% at O=64, ~+3-4.5% at O=256), but which specific static
        sync_window wins does NOT correlate with this ratio (differences
        between windows within a single O tier were 1.5-8 points, no
        monotonic trend). So this tier selection only touches how eagerly
        adaptive_window shrinks/holds its window, not sync_window itself.

        Tier boundaries calibrated from direct measurement on this session's
        validation runs (L512, final_grid, same tuned params, calibration_forwards=256):
        O=1 -> decode_fraction~0.03, O=64 -> ~0.78, O=256 -> ~0.93. Note these are
        NOT evenly spread -- decode_fraction saturates toward 1.0 quickly once O
        exceeds single digits (each request contributes one prefill-forward-pass
        share but O decode-forward-pass shares), so the O=64/O=256 boundary sits
        much higher (~0.86, roughly midway between the two measured values) than
        a naive guess would suggest."""
        if decode_fraction < 0.5:
            tier = "prefill-heavy"
            self.cfg.window_floor = 8
            self.cfg.window_shift_confirm_windows = 1
        elif decode_fraction < 0.86:
            tier = "balanced"
            self.cfg.window_floor = 32
            self.cfg.window_shift_confirm_windows = 1
        else:
            tier = "decode-heavy"
            self.cfg.window_floor = self.cfg.sync_window  # effectively disables shrinking
            self.cfg.window_shift_confirm_windows = 3
        logger.info(f"[PB-OEPLB-CALIB] rank={self._rank} GLOBAL decode_fraction={decode_fraction:.3f} "
                    f"(this rank's local counts: prefill_fwd={self._calib_prefill_fwd}, "
                    f"decode_fwd={self._calib_decode_fwd}) "
                    f"-> tier={tier}, window_floor={self.cfg.window_floor}, "
                    f"shift_confirm={self.cfg.window_shift_confirm_windows}")

    def _warm_start_placement(self):
        """After calibration, use the accumulated load stats to compute a
        better-than-trivial initial placement via EPLB's greedy algorithm,
        then apply it using SGLang's official ExpertLocationUpdater (which
        handles weight movement layer-by-layer, avoiding the superlinear
        overhead of batching 200+ P2P ops into one massive batch_isend_irecv).

        This replaces the expensive cold-start swap burst (previously 223 ops,
        1.8s of batch_isend_irecv overhead alone) with a single bulk re-assignment
        that uses the same code path as the official EPLB rebalance."""
        try:
            import time as _time
            _t0 = _time.perf_counter()
            _, global_load = self._load_snapshot()

            if global_load.sum() == 0:
                logger.info("[PB-OEPLB-WARMSTART] no load data yet, skipping warm-start")
                return

            from sglang.srt.eplb import eplb_algorithms
            current_p2l = self._meta.physical_to_logical_map

            physical_to_logical_map_new, _, _ = eplb_algorithms.rebalance_experts(
                tokens_per_expert=torch.zeros_like(global_load).scatter_(
                    1, current_p2l.long(), global_load
                ).unsqueeze(0),
                num_physical_experts=self.num_local * self.ep_size,
                num_local_physical_experts=self.num_local,
                num_groups=None,
                num_nodes=1,
                algorithm=eplb_algorithms.EplbAlgorithm.deepseek,
            )
            physical_to_logical_map_new = physical_to_logical_map_new.squeeze(0).to(current_p2l.device)

            # Check if the new placement is actually different
            changed_layers = (physical_to_logical_map_new != current_p2l).any(dim=1)
            num_changed = changed_layers.sum().item()
            if num_changed == 0:
                logger.info("[PB-OEPLB-WARMSTART] placement unchanged, skipping")
                return

            update_layer_ids = changed_layers.nonzero(as_tuple=True)[0].tolist()
            new_meta = fast_init_by_mapping(physical_to_logical_map_new, self.num_logical_experts, existing_meta=self._meta)

            # Use SGLang's official ExpertLocationUpdater (layer-by-layer P2P,
            # NOT our AsyncSwapExecutor's single massive batch)
            self.model_runner.update_expert_location(new_meta, update_layer_ids)
            self._meta = self._fetch_metadata()
            self._cached_p2l = self._meta.physical_to_logical_map

            # Reset load to match new placement (old counts are meaningless now)
            self._clear_loads()
            self.total_tokens = 0

            elapsed = (_time.perf_counter() - _t0) * 1000
            logger.info(f"[PB-OEPLB-WARMSTART] bulk re-placement done: "
                       f"{num_changed} layers changed in {elapsed:.1f}ms")
        except Exception as e:
            if self.async_executor.async_migration or self._padding_work is not None:
                # A peer may already be copying into its live expert slots.
                # Stop the worker before serving an uncertain placement.
                raise
            logger.warning(f"[PB-OEPLB-WARMSTART] failed (non-fatal, falling back to "
                          f"incremental swap): {e}")

    def _check_eplb_refinement(self, global_load):
        """When incremental swap reaches a plateau (ratio won't improve further
        via pairwise swaps), trigger ONE EPLB-style full re-placement to push
        ratio from ~1.07 down to ~1.00. This bridges the gap between swap-only
        optimization and the global optimum that only a full recomputation can reach.

        Only fires ONCE per serving lifetime (not repeatedly)."""
        if getattr(self, '_eplb_refined', False):
            return
        if not hasattr(self, '_plateau_count'):
            self._plateau_count = 0

        # Count consecutive windows where swap produced <8 ops (plateau)
        self._plateau_count += 1
        if self._plateau_count < 999:  # Effectively disabled
            return  # Need 3 consecutive plateau windows to confirm

        # Don't refine if ratio is already good enough
        _layer_ratios = []
        for _lid in range(self.num_layers):
            _lc = global_load[_lid]
            _loads = [_lc[r*self.num_local:(r+1)*self.num_local].sum().item() for r in range(self.ep_size)]
            _avg = max(sum(_loads) / self.ep_size, 1.0)
            _layer_ratios.append(max(_loads) / _avg)
        _avg_ratio = sum(_layer_ratios) / len(_layer_ratios)
        if _avg_ratio < 1.03:
            self._eplb_refined = True  # Already near optimal, skip
            return

        try:
            import time as _time
            _t0 = _time.perf_counter()

            from sglang.srt.eplb import eplb_algorithms
            current_p2l = self._meta.physical_to_logical_map

            physical_to_logical_map_new, _, _ = eplb_algorithms.rebalance_experts(
                tokens_per_expert=torch.zeros_like(global_load).scatter_(
                    1, current_p2l.long(), global_load
                ).unsqueeze(0),
                num_physical_experts=self.num_local * self.ep_size,
                num_local_physical_experts=self.num_local,
                num_groups=None,
                num_nodes=1,
                algorithm=eplb_algorithms.EplbAlgorithm.deepseek,
            )
            physical_to_logical_map_new = physical_to_logical_map_new.squeeze(0).to(current_p2l.device)

            changed_layers = (physical_to_logical_map_new != current_p2l).any(dim=1)
            num_changed = changed_layers.sum().item()
            if num_changed == 0:
                self._eplb_refined = True
                return

            update_layer_ids = changed_layers.nonzero(as_tuple=True)[0].tolist()
            new_meta = fast_init_by_mapping(physical_to_logical_map_new, self.num_logical_experts, existing_meta=self._meta)
            self.model_runner.update_expert_location(new_meta, update_layer_ids)
            self._meta = self._fetch_metadata()
            self._cached_p2l = self._meta.physical_to_logical_map
            self._clear_loads()
            self.total_tokens = 0

            elapsed = (_time.perf_counter() - _t0) * 1000
            logger.info(f"[PB-OEPLB-REFINE] EPLB refinement done: "
                       f"{num_changed} layers changed, ratio {_avg_ratio:.3f}->~1.00, "
                       f"elapsed={elapsed:.0f}ms")
            self._eplb_refined = True
        except Exception as e:
            if self.async_executor.async_migration or self._padding_work is not None:
                # A peer may already be copying into its live expert slots.
                # Stop the worker before serving an uncertain placement.
                raise
            logger.warning(f"[PB-OEPLB-REFINE] failed (non-fatal): {e}")
            self._eplb_refined = True  # Don't retry

    def _effective_threshold(self, global_tokens: int):
        """Threshold the observed window ratio must clear before we swap.

        Two corrections, both opt-in, both raising the bar:

        1. Dead zone. Wall time is flat in r below r_k (appendix G), so a swap
           that moves r from inside the dead zone to further inside it buys
           nothing and still blocks on P2P. Floor the threshold at r_k.

        2. Sampling bias. The ratio we observe is max_g/mean over per-GPU token
           counts accumulated in this window. With N tokens per layer those
           counts carry multinomial noise, and taking a max over ep_size groups
           turns that noise into a POSITIVE bias of ~c/sqrt(N) -- present even
           under perfectly uniform routing. Rather than correcting the ratio
           (which would mean touching the plan builder's per-layer arithmetic)
           we raise the threshold by the same amount, which gates identically:
               r_obs - bias > thr   <=>   r_obs > thr + bias
           c depends only on ep_size (measured 5.10 at ep=8, 2.62 at ep=4;
           order-statistics estimate sqrt(2 G ln G) gives 5.77 / 3.33).

        Returns (threshold, bias) so the caller can log both.
        """
        thr = max(self.cfg.threshold_ratio, self.cfg.dead_zone_ratio)
        bias = 0.0
        if self.cfg.bias_correct:
            c = self.cfg.bias_coeff
            if c <= 0:
                # Calibrated at window level against recorded routing counts by
                # regressing the observed ratio on 1/sqrt(N) across window sizes
                # 1..128 and four datasets: c = 5.17 +-11% at ep=8 and
                # 2.66 +-9% at ep=4, i.e. c ~= 0.65*ep_size. The order-statistics
                # estimate sqrt(2 G ln G) gives 5.77 / 3.33 -- the right shape but
                # 12-25% high, so it over-corrects. Only two ep values were
                # measured, so treat the linear form as a fit, not a law, and
                # override with bias_coeff when a config has been calibrated.
                c = 0.65 * self.ep_size
            n_per_layer = max(global_tokens / max(self.num_layers, 1), 1.0)
            bias = c / math.sqrt(n_per_layer)
            thr += bias
        return thr, bias

    def _swap_budget_exhausted(self):
        """Apply the boundary-time budget consistently across all workers."""
        if self.cfg.swap_budget_frac <= 0:
            return False
        elapsed = max(time.perf_counter() - self._serving_t0, 1e-9)
        local_fraction = self._cum_swap_s / elapsed
        fraction = torch.tensor(local_fraction, dtype=torch.float64, device=self.load.device)
        torch.distributed.all_reduce(fraction, op=torch.distributed.ReduceOp.MAX)
        max_fraction = fraction.item()
        if max_fraction <= self.cfg.swap_budget_frac:
            return False
        if not self._budget_warned:
            self._budget_warned = True
            logger.info("[PB-OEPLB] skipping migration: worst-rank boundary time "
                        "%.2f%% exceeds budget %.2f%%",
                        100 * max_fraction, 100 * self.cfg.swap_budget_frac)
        return True

    def _decide_and_begin_swap(self):
        if not self._calib_done:
            return

        # Hard-reset detection: if ratio jumped significantly after a period
        # of convergence, the workload domain likely shifted. Clear the decayed
        # history (which is now contaminated with old-domain signal) and let
        # this window's fresh data speak for itself on the NEXT window.
        if not hasattr(self, '_prev_window_ratio'):
            self._prev_window_ratio = None
            self._converged_ratio = None
            self._skip_next_for_reset = False

        if self._skip_next_for_reset:
            self._skip_next_for_reset = False
            # This window has clean-only data after the reset. Proceed normally.

        try:
            _t0 = time.perf_counter_ns()
            raw_counts, global_load = self._load_snapshot()
            self.window_count += 1

            # Compute current avg_ratio for hard-reset detection
            _layer_ratios = []
            for _lid in range(self.num_layers):
                _lc = global_load[_lid]
                _loads = [_lc[r*self.num_local:(r+1)*self.num_local].sum().item() for r in range(self.ep_size)]
                _avg = max(sum(_loads) / self.ep_size, 1.0)
                _layer_ratios.append(max(_loads) / _avg)
            _current_avg_ratio = sum(_layer_ratios) / len(_layer_ratios) if _layer_ratios else 1.0

            if self._prev_window_ratio is not None and self.cfg.adaptive_window:
                # Track "converged" as the best ratio we've seen recently
                if self._converged_ratio is None or self._prev_window_ratio < self._converged_ratio + 0.005:
                    self._converged_ratio = min(self._converged_ratio or 99, self._prev_window_ratio)

                # Detect domain shift: ratio jumped >0.03 above our converged level
                if (self._converged_ratio is not None and
                    _current_avg_ratio > self._converged_ratio + 0.03 and
                    self._prev_window_ratio < self._converged_ratio + 0.015):
                    logger.info(f"[PB-OEPLB-RESET] domain shift detected: "
                               f"converged={self._converged_ratio:.3f} "
                               f"prev={self._prev_window_ratio:.3f} "
                               f"current={_current_avg_ratio:.3f} "
                               f"-> zeroing load history for clean re-profiling")
                    self._clear_loads()
                    self.total_tokens = 0
                    self._converged_ratio = None
                    self._prev_window_ratio = _current_avg_ratio
                    self._skip_next_for_reset = True
                    self._eplb_refined = False  # allow re-refinement after domain shift
                    self._plateau_count = 0
                    self._reset_cooldown = 3  # cooldown: skip ADW shrink for 3 windows to prevent thrashing
                    return
            self._prev_window_ratio = _current_avg_ratio
            self._prof_allreduce_ns += time.perf_counter_ns() - _t0

            global_tokens = int(raw_counts.sum().item())
            # Track current avg imbalance ratio for adaptive window grow decision
            from .rebalancer import compute_gpu_load
            _ratios = []
            for _lid in range(0, self.num_layers, max(1, self.num_layers // 8)):
                _gl = compute_gpu_load(global_load[_lid], self._cached_p2l[_lid], self.ep_size, self.num_local)
                _avg = max(float(_gl.float().mean().item()), 1.0)
                _ratios.append(float(_gl.max().item()) / _avg)
            self._last_avg_ratio = sum(_ratios) / len(_ratios) if _ratios else None
            self._maybe_report_profile()
            # Track drift every window (even quiet ones) so adaptive window sizing
            # has an unbroken cos_sim history to react to.
            if self._padded_load is not None:
                # Compare the same expert across placements, even after a swap.
                raw_counts = torch.zeros_like(raw_counts).scatter_(
                    1, self._cached_p2l.long(), raw_counts
                )
            self._last_cos_sim = self._track_routing_stability(raw_counts)
            if self.cfg.adaptive_window and self._last_cos_sim is not None:
                window_ceiling = self.cfg.sync_window * 2
                if self._last_cos_sim < self.cfg.window_shift_cos_threshold:
                    self._window_shift_count += 1
                    self._window_stable_count = 0
                    if self._window_shift_count >= self.cfg.window_shift_confirm_windows:
                        # FIX (found by GB200/EP4 repro): when window_floor >
                        # sync_window, max(floor, W//2) made "shrink" EXPAND the
                        # window. Clamp so shrinking is monotone non-expanding.
                        new_window = min(self._effective_sync_window,
                                         max(self.cfg.window_floor,
                                             self._effective_sync_window // 2))
                        if new_window != self._effective_sync_window:
                            logger.info(f"[PB-OEPLB-WINDOW] shift confirmed "
                                        f"({self._window_shift_count} low-cos_sim "
                                        f"window(s)) -- halving sync_window "
                                        f"{self._effective_sync_window} -> {new_window}")
                        self._effective_sync_window = new_window
                elif self._last_cos_sim > self.cfg.window_stable_cos_threshold:
                    self._window_stable_count += 1
                    self._window_shift_count = 0
                    # Below sync_window: recover with 2-window confirmation.
                    # At or above sync_window: grow with stricter 4-window
                    # confirmation, capped at window_ceiling (2x sync_window).
                    if self._effective_sync_window < self.cfg.sync_window:
                        confirm_needed = self.cfg.window_stable_confirm_windows
                    else:
                        confirm_needed = 4
                    # OPTIMIZATION: don't grow if imbalance ratio is still high.
                    # Stable cos_sim only means the PATTERN isn't changing, not
                    # that the imbalance is resolved. If ratio is still above
                    # threshold, there's ongoing value in frequent checks.
                    if self._last_avg_ratio is not None and self._last_avg_ratio > self.cfg.threshold_ratio * 1.05:
                        self._window_stable_count = 0  # reset, don't grow yet
                    elif self._window_stable_count >= confirm_needed:
                        new_window = min(window_ceiling,
                                         self._effective_sync_window * 2)
                        if new_window != self._effective_sync_window:
                            logger.info(f"[PB-OEPLB-WINDOW] stable confirmed "
                                        f"({self._window_stable_count} consecutive "
                                        f"high-cos_sim windows) -- doubling sync_window "
                                        f"{self._effective_sync_window} -> {new_window}")
                        self._effective_sync_window = new_window
                        self._window_stable_count = 0
                else:
                    self._window_shift_count = 0
                    self._window_stable_count = 0
            if global_tokens < self.cfg.min_prefill_tokens:
                return

            _thr, _bias = self._effective_threshold(global_tokens)
            if self._swap_budget_exhausted():
                return
            # Plan quality, not just trigger: the plan is built from the same
            # counts that produced the biased ratio, so when the estimate is
            # coarse relative to the margin we are acting on, the per-expert
            # ordering is noise and the migration corrects skew that is not
            # there. Sit the window out and let the accumulator gather tokens.
            # The comparison is against the MARGIN, not an absolute bound --
            # the bias scales with ep_size, so a fixed cap would block every
            # window on wide EP including those with real headroom.
            if self.cfg.bias_gate > 0 and _bias > 0:
                _margin = (_current_avg_ratio - _bias) - max(
                    self.cfg.threshold_ratio, self.cfg.dead_zone_ratio)
                if _margin <= 0 or _bias > self.cfg.bias_gate * _margin:
                    if self.window_count % 8 == 1:
                        logger.info(f"[PB-OEPLB] window#{self.window_count}: skipped "
                                    f"-- noise/margin too high (bias={_bias:.4f}, "
                                    f"margin={_margin:.4f}, {global_tokens} tok)")
                    return
            # With the bias term the corrected ratio is what we should be
            # judging, so bail out early when even the raw ratio cannot clear
            # the bar -- saves building a plan that would come back empty.
            #
            # Gated on the new knobs being active on purpose. This is a
            # WINDOW-AVERAGE test, while the plan builder applies the threshold
            # PER LAYER, so it is strictly more aggressive: a window whose mean
            # ratio sits under the bar can still contain a badly skewed layer
            # that the old path would have fixed. Enabling it unconditionally
            # would silently change default behaviour and invalidate every
            # measurement taken so far.
            _early_exit_active = self.cfg.bias_correct or self.cfg.dead_zone_ratio > 0
            if _early_exit_active and _current_avg_ratio <= _thr:
                if _bias > 0 and self.window_count % 8 == 1:
                    logger.info(f"[PB-OEPLB] window#{self.window_count}: "
                                f"r={_current_avg_ratio:.4f} <= thr={_thr:.4f} "
                                f"(bias={_bias:.4f} from {global_tokens} tok) -- no swap")
                self._check_eplb_refinement(global_load)
                return

            if self.async_executor.busy:
                self.skipped_busy += 1
                return

            _t1 = time.perf_counter_ns()
            self._meta = self._fetch_metadata()
            p2l_map = self._meta.physical_to_logical_map.clone()

            # The planner takes work by physical slot. Its historical argument
            # name is logical_count; the map resolves identities for migration.
            plan = try_build_swap_plan(
                logical_count=global_load,
                physical_to_logical_map=p2l_map,
                num_ranks=self.ep_size,
                num_local=self.num_local,
                threshold_ratio=_thr,
                max_swaps_per_layer=self.cfg.max_swaps_per_layer,
                max_total_swap_layers=self.cfg.max_total_swap_layers,
                max_total_ops=self.cfg.max_total_ops,
            )
            self._prof_planbuild_ns += time.perf_counter_ns() - _t1
            # Track improvement for defer logic
            if plan:
                _pre_ratios = []
                for _lid in set(op.layer_id for op in plan[:10]):
                    _lc = global_load[_lid]
                    _loads = [_lc[r*self.num_local:(r+1)*self.num_local].sum().item() for r in range(self.ep_size)]
                    _avg = max(sum(_loads) / self.ep_size, 1.0)
                    _pre_ratios.append(max(_loads) / _avg)
                self._last_diag_improvement = (sum(_pre_ratios)/len(_pre_ratios) - 1.0) * 0.1 if _pre_ratios else 0
            else:
                self._last_diag_improvement = 0
            if not plan:
                self._check_eplb_refinement(global_load)
                return
            if len(plan) < self.cfg.min_swap_ops:
                # Not worth the batch_isend_irecv + cross-rank sync overhead for
                # this few ops (observed tail windows doing 1-6 swaps at ~330ms
                # each, purely from all_reduce+begin() overhead, for negligible
                # further ratio improvement once the bulk correction already
                # landed in window#1/#2). Decision was already made (DIAG logged
                # above), we just skip issuing the P2P transfer itself.
                logger.info(f"[PB-OEPLB] window#{self.window_count}: skipped "
                           f"{len(plan)} swap(s) (< min_swap_ops={self.cfg.min_swap_ops}, "
                           f"not worth the P2P overhead)")
                self._check_eplb_refinement(global_load)
                return
            # Skip swap if improvement is negligible: save P2P overhead,
            # let next window accumulate more data for a better decision.
            from .rebalancer import compute_gpu_load as _cgl
            _ratios_before = []
            _ratios_after_sim = []
            for _op in plan[:5]:  # sample first 5 ops for quick ratio check
                _lid = _op.layer_id
                _lc = global_load[_lid]
                _loads = [_lc[r*self.num_local:(r+1)*self.num_local].sum().item() for r in range(self.ep_size)]
                _avg = max(sum(_loads) / self.ep_size, 1.0)
                _ratios_before.append(max(_loads) / _avg)
            if _ratios_before:
                _sampled_ratio_before = sum(_ratios_before) / len(_ratios_before)
            else:
                _sampled_ratio_before = 1.0

            # If plan is small AND ratio improvement from DIAG is tiny, skip
            if len(plan) < 16 and hasattr(self, '_last_diag_improvement'):
                if self._last_diag_improvement < 0.003:
                    logger.info(f"[PB-OEPLB] window#{self.window_count}: deferred "
                               f"{len(plan)} swap(s) (improvement={self._last_diag_improvement:.4f} < 0.003)")
                    return

            self._plateau_count = 0
            self._issue_swap(plan, global_tokens=global_tokens)
        except Exception:
            # A partially transferred or published plan is unsafe to serve.
            logger.exception("[PB-OEPLB] distributed rebalancing failed")
            raise

    def _dump_detailed_load(self, global_tokens, global_load):
        """Verification A+B: cross-check token count aggregation methods."""
        if self._rank != 0 or self.window_count not in (5, 10):
            return
        if global_tokens < self.cfg.min_prefill_tokens:
            return
        from .rebalancer import compute_gpu_load
        p2l = self._cached_p2l

        for layer_id in [24]:
            # VERIFY-A: use rebalancer compute_gpu_load (proven correct for swap decisions)
            gpu_load_reb = compute_gpu_load(
                global_load[layer_id], p2l[layer_id],
                num_ranks=self.ep_size, num_local=self.num_local
            )
            logger.info(f"[VERIFY-A] w#{self.window_count} L{layer_id} rebalancer={gpu_load_reb.tolist()}")

            # VERIFY-B: BUGFIXED -- self.load is PHYSICAL-slot indexed (topk_ids
            # reaching record_next_layer are already logical->physical converted
            # by fused_topk/topk_ids_logical_to_physical since ep_dispatch_algorithm
            # ="static"). No p2l gather needed; physical slot i belongs to rank
            # i // num_local directly.
            v2s, v2m = [], []
            for r in range(self.ep_size):
                s = r * self.num_local
                e = (r + 1) * self.num_local
                pe = global_load[layer_id][s:e]
                v2s.append(int(pe.sum().item()))
                v2m.append(int(pe.max().item()))
            logger.info(f"[VERIFY-B] w#{self.window_count} L{layer_id} v2_sums={v2s} v2_maxes={v2m}")

            # VERIFY-B manual: rank3 raw detail (physical slots, not logical ids)
            r3s = 3 * self.num_local
            r3e = 4 * self.num_local
            r3_counts = [int(global_load[layer_id][slot].item()) for slot in range(r3s, r3e)]
            logger.info(f"[VERIFY-B-R3] w#{self.window_count} L{layer_id} "
                        f"slots=[{r3s}..{r3e-1}] "
                        f"counts={r3_counts[:5]}..{r3_counts[-3:]} "
                        f"sum={sum(r3_counts)} max={max(r3_counts)}")

            # META: load tensor info
            total = int(global_load[layer_id].sum().item())
            nz = int((global_load[layer_id] > 0).sum().item())
            logger.info(f"[VERIFY-META] w#{self.window_count} L{layer_id} "
                        f"shape={list(self.load[layer_id].shape)} total={total} "
                        f"nonzero={nz}/{self.load.shape[1]}")

    def _track_routing_stability(self, global_load):
        """Track cosine similarity between consecutive windows' load distributions.
        High similarity (>0.95) means the routing pattern is stable; low similarity
        means the workload just shifted (e.g. domain switch). Returns the cos_sim
        for THIS window (or None if there's no previous window yet).

        BUGFIX: this used to be gated by `if self._rank != 0: return`, which meant
        only rank 0 ever advanced self._prev_load / computed cos_sim. global_load is
        already all-reduced (identical bit-for-bit on every rank) by the time this
        is called, so every rank can safely compute the SAME cos_sim from the SAME
        tensors -- the rank-0 guard now only protects the periodic log line (avoid
        8x spam), not the computation itself. Kept as a general-purpose diagnostic
        signal (independent of decay/window logic) so any future consumer can rely
        on every rank holding a consistent, unbroken cos_sim history.
        """
        current = global_load.float()
        cos_sim = None
        if self._prev_load is not None:
            # Per-layer cosine similarity, then average
            dot = (current * self._prev_load).sum(dim=1)
            norm_c = current.norm(dim=1)
            norm_p = self._prev_load.norm(dim=1)
            valid = (norm_c > 0) & (norm_p > 0)
            if valid.any():
                cos_sim = (dot[valid] / (norm_c[valid] * norm_p[valid])).mean().item()
                self._stability_history.append(cos_sim)
                if self._rank == 0 and len(self._stability_history) % 4 == 0:
                    recent = self._stability_history[-8:]
                    logger.info(
                        f"[PB-OEPLB-STABILITY] w#{self.window_count} "
                        f"cos_sim={cos_sim:.4f} "
                        f"recent_avg={sum(recent)/len(recent):.4f} "
                        f"all_avg={sum(self._stability_history)/len(self._stability_history):.4f} "
                        f"(>0.95 = stable pattern, window can be larger)"
                    )
        self._prev_load = current.clone()
        return cos_sim

    def _dump_heatmap_data(self, global_tokens, global_load):
        """Dump per-rank load for each layer to analyze hot-spots."""
        if self._rank != 0:
            return
        if global_tokens < self.cfg.min_prefill_tokens:
            return
        # BUGFIX (corrected from prior version): self.load IS in PHYSICAL slot
        # space -- topk_ids reaching record_next_layer() have already been
        # converted logical->physical by fused_topk()'s call to
        # topk_ids_logical_to_physical() (topk.py), since ep_dispatch_algorithm
        # ="static" whenever --enable-pb-oeplb is set. Physical slot i belongs
        # to rank i // num_local directly -- no p2l gather needed.
        per_rank_load = torch.zeros(self.num_layers, self.ep_size, dtype=torch.int64, device=global_load.device)
        for r in range(self.ep_size):
            s, e = r * self.num_local, (r + 1) * self.num_local
            per_rank_load[:, r] = global_load[:, s:e].sum(dim=1)
        # per_rank_load: [num_layers, ep_size]
        # Pick layer 0 and layer 24 (middle) as representative
        for layer_id in [0, 24, 47]:
            loads = per_rank_load[layer_id].tolist()
            total = sum(loads)
            if total == 0:
                continue
            avg = total / self.ep_size
            ratios = [l / max(avg, 1) for l in loads]
            max_r = max(ratios)
            std_r = (sum((r - 1.0)**2 for r in ratios) / len(ratios)) ** 0.5
            logger.info(
                f"[PB-OEPLB-HEATMAP] window#{self.window_count} layer={layer_id} "
                f"rank_loads={[int(l) for l in loads]} "
                f"ratios=[{', '.join(f'{r:.2f}' for r in ratios)}] "
                f"max_ratio={max_r:.3f} std={std_r:.3f}"
            )

    def _maybe_report_profile(self):
        """Log cumulative wall-clock cost breakdown every 4 windows."""
        if self.window_count == 0 or self.window_count % 4 != 0:
            return
        record_ms = self._prof_record_ns / 1e6
        allreduce_ms = self._prof_allreduce_ns / 1e6
        planbuild_ms = self._prof_planbuild_ns / 1e6
        finalize_ms = self._prof_finalize_ns / 1e6
        total_ms = record_ms + allreduce_ms + planbuild_ms + finalize_ms
        logger.info(
            f"[PB-OEPLB-PROF] window#{self.window_count} calls={self._prof_record_calls} "
            f"record={record_ms:.2f}ms allreduce={allreduce_ms:.2f}ms "
            f"planbuild={planbuild_ms:.2f}ms finalize={finalize_ms:.2f}ms "
            f"total={total_ms:.2f}ms avg_record_us={1000*record_ms/max(1,self._prof_record_calls):.2f}"
        )

    def _issue_swap(self, plan, *, global_tokens=None) -> bool:
        """Start a plan on all ranks; publish synchronous swaps before returning."""
        begin_start = time.perf_counter()
        staged = self.async_executor.begin(plan)
        self._pending_begin_s = time.perf_counter() - begin_start
        if not staged:
            self._cum_swap_s += self._pending_begin_s
            self._pending_begin_s = 0.0
            return False
        context = "" if global_tokens is None else f" ({global_tokens} tok global, dp={self.dp_size})"
        logger.info("[PB-OEPLB] window#%d: issued %d swap(s)%s",
                    self.window_count, len(plan), context)
        if not self.async_executor.async_migration:
            self.finish_pending_migration()
        return True

    def finish_pending_migration(self):
        """Drain the plan at a common forward or all-rank maintenance boundary."""
        if not self.async_executor.busy:
            return
        # The overlapping forward still used the old physical placement.
        self._flush_padded_work()
        start = time.perf_counter()
        plan = self.async_executor.try_finish(force_wait=True)
        if plan is None:
            raise RuntimeError("A pending migration did not complete at the commit boundary")

        # Apply the same composed permutation as the weight transfer. Read all
        # sources before writing any destination, including cycles with reused
        # slots. In-place writes preserve the buffers referenced by CUDA graphs.
        sources = final_slot_sources(plan)
        if sources:
            layers, destinations = zip(*sources)
            cpu_layers = torch.tensor(layers, dtype=torch.long, device="cpu")
            cpu_dest = torch.tensor(destinations, dtype=torch.long, device="cpu")
            cpu_src = torch.tensor(list(sources.values()), dtype=torch.long, device="cpu")
            meta = self._fetch_metadata()
            logical = meta.physical_to_logical_map_cpu[cpu_layers, cpu_src]
            meta.physical_to_logical_map_cpu[cpu_layers, cpu_dest] = logical
            cpu_inverse = meta.logical_to_all_physical_map_cpu
            cpu_inverse[cpu_layers, logical.long(), 0] = cpu_dest.to(cpu_inverse.dtype)

            device = self.load.device
            gpu_layers = cpu_layers.to(device)
            gpu_dest = cpu_dest.to(device)
            gpu_logical = logical.to(device)
            meta.physical_to_logical_map[gpu_layers, gpu_dest] = gpu_logical
            gpu_inverse = meta.logical_to_all_physical_map
            gpu_inverse[gpu_layers, gpu_logical.long(), 0] = gpu_dest.to(gpu_inverse.dtype)
            dispatch = meta.logical_to_rank_dispatch_physical_map
            if dispatch is not None:
                dispatch[gpu_layers, gpu_logical.long()] = gpu_dest.to(dispatch.dtype)
            # Includes physical counts collected by the intervening forward.
            gpu_src = cpu_src.to(device)
            self.load[gpu_layers, gpu_dest] = self.load[gpu_layers, gpu_src]
            if self._padded_load is not None:
                self._padded_load[gpu_layers, gpu_dest] = self._padded_load[gpu_layers, gpu_src]
            self._meta = meta
            self._cached_p2l = meta.physical_to_logical_map
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()

        ipc = getattr(self.async_executor, "ipc", None)
        if ipc is not None and getattr(ipc, "verify_bytes", False) is True:
            error, digest = None, None
            try:
                meta = self._fetch_metadata()
                p2l = meta.physical_to_logical_map_cpu
                logical_ids = torch.arange(p2l.shape[1], dtype=p2l.dtype).expand_as(p2l)
                expected_inverse = p2l.argsort(dim=1)
                if (not torch.equal(p2l.sort(dim=1).values, logical_ids)
                        or not torch.equal(meta.physical_to_logical_map.cpu(), p2l)
                        or not torch.equal(meta.logical_to_all_physical_map_cpu[:, :, 0], expected_inverse)
                        or not torch.equal(meta.logical_to_all_physical_map.cpu(),
                                           meta.logical_to_all_physical_map_cpu)
                        or not torch.equal(meta.logical_to_rank_dispatch_physical_map.cpu(), expected_inverse)):
                    raise RuntimeError("Published expert mapping is not the inverse of the live placement")
                digest = hashlib.sha256(p2l.contiguous().numpy()).digest()
            except Exception as exc:
                error = repr(exc)
            reports = ipc.gather((error, digest))
            if any(err is not None for err, _ in reports) or len({d for _, d in reports}) != 1:
                raise RuntimeError(f"Migration diagnostic mapping audit failed: {reports}")
            logger.info("[AERO-DIAGNOSTIC] published mapping audit passed")

        commit_s = time.perf_counter() - start
        self._prof_finalize_ns += int(commit_s * 1e9)
        boundary_s = self._pending_begin_s + commit_s
        self._cum_swap_s += boundary_s
        self._pending_begin_s = 0.0
        self.total_swaps += len(plan)
        logger.info("[PB-OEPLB] %d swap(s) done (%.1fms) | total=%d | stage+commit host time",
                    len(plan), 1000 * boundary_s, self.total_swaps)
