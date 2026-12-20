"""Check the migration view audit against FP8 parameter storage replacement."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "OEPLB"))
from src.controller import _validate_fp8_weight_views


class QwenLiveWeightTests(unittest.TestCase):
    def test_postprocessing_replaces_cached_storage(self):
        experts = torch.nn.Module()
        for name in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
            dtype = torch.float8_e4m3fn if name.endswith("_weight") else torch.float32
            experts.register_parameter(name, torch.nn.Parameter(torch.empty(16, 2, dtype=dtype),
                                                               requires_grad=False))
        model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(
            mlp=SimpleNamespace(experts=experts))]))
        cached = {0: [p.data for p in experts.parameters()]}
        _validate_fp8_weight_views(model, cached, range(1), 16)
        # The pinned loader requantizes into new storage after model.load_weights.
        for parameter in experts.parameters():
            parameter.data = parameter.data.clone()
        with self.assertRaisesRegex(ValueError, "unexpected routed tensor"):
            _validate_fp8_weight_views(model, cached, range(1), 16)
        current = {0: [p.data for p in experts.parameters()]}
        _validate_fp8_weight_views(model, current, range(1), 16)


if __name__ == "__main__":
    unittest.main()
