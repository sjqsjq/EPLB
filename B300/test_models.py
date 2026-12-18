"""Check model identity and partial download recovery without Hub access or real weights."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import models as m
else:
    import models as m


def config(key):
    spec = m.MODELS[key]
    c = dict(model_type=spec.model_type, num_hidden_layers=spec.layers,
             hidden_size=spec.hidden, moe_intermediate_size=spec.intermediate,
             num_experts_per_tok=spec.top_k)
    if key == "q235":
        c["num_experts"] = 128
    elif key == "v41flash":
        c.update(model_type="deepseek_v41_text", n_routed_experts=384, n_shared_experts=1)
        return dict(model_type="deepseek_v41", text_config=c,
                    quantization_config=dict(quant_method="fp8", expert_dtype="fp4",
                                             weight_block_size=[32, 32]))
    else:
        c.update(n_routed_experts=256, n_shared_experts=1, first_k_dense_replace=3, moe_layer_freq=1)
    c["quantization_config"] = dict(quant_method="fp8", weight_block_size=[128, 128])
    return c


class ModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.api = Mock()
        self.snapshot = Mock(side_effect=self.install)
        self.hub = SimpleNamespace(HfApi=lambda: self.api, snapshot_download=self.snapshot,
                                   hf_hub_download=self.install_config)
        mock = patch.dict(sys.modules, huggingface_hub=self.hub)
        mock.start()
        self.addCleanup(mock.stop)
        self.select("v3")

    def select(self, key):
        self.files = {"config.json": json.dumps(config(key)), "tokenizer.json": "{}",
                      "tokenizer_config.json": "{}", "model-1.safetensors": "abc",
                      m.INDEX: json.dumps({"weight_map": {"a": "model-1.safetensors"}})}
        self.api.model_info.return_value = SimpleNamespace(
            sha="a"*40, siblings=[SimpleNamespace(rfilename=name, size=len(contents))
                                 for name, contents in self.files.items()])

    def install_config(self, **kwargs):
        self.assertEqual(kwargs["revision"], "a"*40)
        self.assertEqual(kwargs["filename"], "config.json")
        config = Path(kwargs["cache_dir"]) / "config.json"
        config.write_text(self.files["config.json"])
        return str(config)

    def test_inspect_no_weights(self):
        for key in ("v41flash", "glm53"):
            self.select(key)
            report = m.fetch(self.root, key, inspect_only=True)
            self.assertFalse(report["legacy_supported"])
            self.assertEqual(report["status"], "metadata_only")
            self.assertEqual(json.loads((self.root/"private"/(key+".metadata.json")).read_text()), report)
            self.assertEqual(list((self.root/"models"/key).iterdir()), [])
        self.snapshot.assert_not_called()
        self.api.model_info.side_effect = AssertionError("unexpected re-resolution")
        self.assertEqual(m.fetch(self.root, "glm53", reserve_gib=0)["revision"], report["revision"])

    def install(self, **kwargs):
        self.assertEqual(kwargs["revision"], "a"*40)
        for name, contents in self.files.items():
            (Path(kwargs["local_dir"])/name).write_text(contents)

    def test_all_profiles(self):
        for key in ("q235", "v3", "v41flash", "glm53"):
            self.select(key)
            result = m.fetch(self.root, key, reserve_gib=0)
            self.assertEqual(result["model_id"], key)
            self.assertEqual(result["repo"], m.MODELS[key].repo)
            self.assertEqual(result["moe_layers"], {"v3": 58, "v41flash": 40, "q235": 94, "glm53": 75}[key])
            self.assertEqual(result["revision"], "a"*40)
            self.assertTrue((self.root/"private"/(key + ".pin.json")).is_file())
        self.assertEqual(self.snapshot.call_count, 4)

    def test_wrong_geometry_and_weights(self):
        with self.assertRaises(ValueError):
            m.infer_model_id(config("glm53"), "q235")
        with self.assertRaises(ValueError):
            m.infer_model_id({**config("v41flash"), "text_config": {}})
        with self.assertRaises(ValueError):
            m.infer_model_id({**config("v41flash"), "quantization_config": {}})
        m.fetch(self.root, "v3", reserve_gib=0)
        with self.assertRaises(ValueError):
            m.check_model(self.root/"models"/"v3", "glm53")
        (self.root/"models"/"v3"/"model-1.safetensors").write_text("shorter")
        with self.assertRaises(ValueError):
            m.check_model(self.root/"models"/"v3", "v3")

    def test_resume_uses_original_pin(self):
        self.snapshot.side_effect = [OSError("connection dropped")]
        with self.assertRaises(OSError):
            m.fetch(self.root, "v3", reserve_gib=0)
        self.api.model_info.side_effect = AssertionError("unexpected re-resolution")
        self.snapshot.side_effect = self.install
        result = m.fetch(self.root, "v3", reserve_gib=0)
        self.assertEqual(m.fetch(self.root, "v3", reserve_gib=0), result)
        self.assertEqual(self.snapshot.call_count, 2)

    def test_space_before_download(self):
        with patch.object(m.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaises(OSError):
                m.fetch(self.root, "v3")
        self.snapshot.assert_not_called()

    def test_strict_metadata_changed(self):
        m.fetch(self.root, "v3", reserve_gib=0)
        path = self.root/"models"/"v3"
        (path/"tokenizer.json").write_text("[]")
        with self.assertRaises(ValueError):
            m.check_model(path, "v3")


if __name__ == "__main__":
    unittest.main()
