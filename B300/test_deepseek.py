"""CPU fixtures for the pinned V3 path. No service or GPU is launched."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "OEPLB"))
from src.config import PBOEPLBConfig, resolve_padding_alignment
from src.controller import PBOEPLBController, _validate_v3_weights


class V3Tests(unittest.TestCase):
    def test_alignment_and_incompatible_paths(self):
        hf = NS(model_type="deepseek_v3", num_hidden_layers=61, first_k_dense_replace=3,
                moe_layer_freq=1, n_routed_experts=256, n_shared_experts=1,
                num_experts_per_tok=8, hidden_size=7168, moe_intermediate_size=2048)
        args = NS(ep_size=8, tp_size=8, dp_size=8, enable_dp_attention=True,
                  moe_runner_backend="deep_gemm", moe_a2a_backend="deepep",
                  deepep_mode="normal", disable_shared_experts_fusion=True,
                  ep_dispatch_algorithm="static", disable_cuda_graph=True)
        model = NS(hf_config=hf, quantization="fp8")
        runner = NS(device="cuda", server_args=args, model_config=model)
        cfg = PBOEPLBConfig(enable_aero=True)
        modules = {"sglang.srt.layers.moe.token_dispatcher.deepep":
                   NS(normal_expert_alignment=lambda: 128)}
        with patch.dict(sys.modules, modules), patch("torch.version.hip", None):
            self.assertEqual(resolve_padding_alignment(cfg, runner), ("fixed", 128, False))
            for obj, attr, value in (
                (hf, "first_k_dense_replace", 0), (hf, "num_experts_per_tok", 9),
                (args, "disable_shared_experts_fusion", False), (args, "ep_size", 4),
                (args, "deepep_mode", "auto"), (args, "ep_num_redundant_experts", 16),
                (model, "quantization", None),
            ):
                with self.subTest(attr=attr), patch.object(obj, attr, value, create=True):
                    with self.assertRaises(ValueError):
                        resolve_padding_alignment(cfg, runner)

    def test_physical_ids_need_real_layer_and_eight_columns(self):
        ctrl = NS(_should_record_this_batch=True, _padding_work=None, _deepseek_v3=True,
                  cfg=NS(min_record_tokens=1))
        for layer, cols in ((None, 8), (2, 8), (61, 8), (3, 9)):
            with self.assertRaisesRegex(RuntimeError, "real layer IDs"):
                PBOEPLBController.record_next_layer(ctrl, torch.zeros(2, cols), layer)

    def test_executor_has_all_routed_scales_and_no_shared_weights(self):
        experts = torch.nn.Module()
        for name in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
            dtype = torch.float8_e4m3fn if name.endswith("_weight") else torch.float32
            experts.register_parameter(name, torch.nn.Parameter(torch.empty(32, 2, dtype=dtype),
                                                               requires_grad=False))
        layer = NS(mlp=NS(experts=experts, num_fused_shared_experts=0, shared_experts=object()))
        model = NS(model=NS(layers=[None] * 3 + [layer] * 58))
        routed = {i: [p.data for p in experts.parameters()] for i in range(3, 61)}
        _validate_v3_weights(model, routed)
        with self.assertRaisesRegex(ValueError, "routed layers"):
            _validate_v3_weights(model, {**routed, 0: []})
        with self.assertRaisesRegex(ValueError, "scales"):
            _validate_v3_weights(model, {**routed, 3: routed[3][:-1]})
        routed[3][-1] = routed[3][-1].clone()
        with self.assertRaisesRegex(ValueError, "unexpected routed tensor"):
            _validate_v3_weights(model, routed)


if __name__ == "__main__":
    unittest.main()
