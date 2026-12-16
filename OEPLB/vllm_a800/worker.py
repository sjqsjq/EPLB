"""vLLM v0.33.0 V1 worker selection. Only AERO replaces the real EPLB step."""
from __future__ import annotations

import os

from vllm.distributed import get_ep_group
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker

from .runtime import Runtime, emit, map_id, observe_triton


class MeasuredRunner(GPUModelRunner):
    """Skip EPLB policy updates for the fixed serial warm-up, identically across methods."""
    n_real = 0
    n_warmup = 8

    def eplb_step(self, is_dummy=False, is_profile=False):
        if is_profile:
            return super().eplb_step(is_dummy=is_dummy, is_profile=True)
        state = self.eplb_state
        if state is None:
            raise RuntimeError("missing EPLB state")
        if is_dummy or self.n_real < self.n_warmup:
            for ms in state.model_states.values():
                ms.expert_load_pass.zero_()
            if not is_dummy:
                self.n_real += 1
                if self.n_real == self.n_warmup:
                    emit(get_ep_group().rank_in_group, event="warmup_complete", forwards=self.n_real)
            return
        self.n_real += 1
        self.real_step(state)

    def real_step(self, state):
        # The EPLB comparator uses the upstream policy and transfer executor.
        boundary = state.expert_rearrangement_step + 1 >= state.expert_rearrangement_step_interval
        super().eplb_step()
        if boundary:
            ms = next(iter(state.model_states.values()))
            emit(get_ep_group().rank_in_group, event="native_boundary",
                 step=self.n_real-self.n_warmup,
                 active_map=map_id(ms.physical_to_logical_map.cpu().numpy()))


class AeroRunner(MeasuredRunner):
    aero = None

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        self.aero = Runtime(self)

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        if self.n_real >= self.n_warmup:
            n = self.input_batch.num_reqs
            self.aero.begin(num_scheduled_tokens,
                            self.input_batch.num_computed_tokens_cpu[:n],
                            self.input_batch.num_prompt_tokens[:n])
        return super()._prepare_inputs(scheduler_output, num_scheduled_tokens)

    def _model_forward(self, *args, **kwargs):
        if self.aero is not None and self.aero.record:
            with observe_triton(self.aero.observe):
                return super()._model_forward(*args, **kwargs)
        return super()._model_forward(*args, **kwargs)

    def real_step(self, state):
        self.aero.finish()

    def shutdown(self):
        if self.aero is not None:
            self.aero.shutdown()
        super().shutdown()


class A800Worker(Worker):
    def _make_model_runner(self):
        if self.use_v2_model_runner:
            raise RuntimeError("Set VLLM_USE_V2_MODEL_RUNNER=0")
        mode = os.environ["AERO_METHOD"]
        runner = {"aero": AeroRunner, "eplb": MeasuredRunner}[mode]
        return runner(self.vllm_config, self.device)
