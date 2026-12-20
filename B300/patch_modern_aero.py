"""Install isolated SGLang 1.0.1 hooks without changing either baseline package."""
import argparse
import importlib.metadata
import importlib.util
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def replace(path, *changes):
    text = path.read_text()
    for anchor, replacement in changes:
        if text.count(anchor) != 1:
            raise RuntimeError(f"Review changed upstream source in {path.name}: {anchor!r}")
        text = text.replace(anchor, replacement)
    compile(text, str(path), "exec")
    path.write_text(text)


def patch(package):
    srt = package/"srt"
    hooks = srt/"managers/pb_oeplb"
    hooks.mkdir()
    for src in (HERE.parent/"OEPLB/src").glob("*.py"):
        shutil.copyfile(src, hooks/src.name)
    shutil.copyfile(HERE/"modern_aero_hooks.py", hooks/"modern.py")
    replace(hooks/"controller.py",
            ("from .config import PBOEPLBConfig, resolve_padding_alignment",
             "from .config import PBOEPLBConfig\nfrom .modern import resolve_padding_alignment"),
            ('getattr(forward_batch, "num_token_non_padded_cpu", None)',
             'forward_batch.global_num_token_non_padded_cpu'),
            ("        if getattr(self, \"_deepseek_v3\", False) and samples:", """        if samples:
            totals = logical.sum(dim=1)
            first = self.first_moe
            if (totals[:first].any() or totals[first] <= 0 or totals[first] % self.topk
                    or (totals[first:] != totals[first]).any()):
                raise RuntimeError("Incomplete modern top-k routing")
        if getattr(self, "_deepseek_v3", False) and samples:"""))
    use = "from sglang.srt.managers.pb_oeplb import modern as _aero"
    anchor = "        self.forward_pass_id += 1\n"
    end = '        output.expert_distribution_metrics = recorder_outputs.get("metrics")'
    replace(srt/"model_executor/model_runner.py",
            (anchor, anchor + f"        {use}\n        _aero.start(self, forward_batch)\n"),
            (end, "        _aero.end(forward_batch)\n"+end))
    logical = "    capture_routed_experts_if_allowed(topk_config, layer_id, routed_topk_ids)"
    physical = "    return topk_ids, topk_weights, recorder_topk_ids"
    replace(srt/"layers/moe/topk.py",
            (logical, f"    {use}\n    _aero.logical(routed_topk_ids)\n"+logical),
            (physical, "    _aero.physical(topk_ids, layer_id, expert_location_dispatch_info)\n"+physical))
    before = "        npu_quantization_opts = self._get_quantization_kwargs(buffer)"
    replace(srt/"layers/moe/token_dispatcher/deepep.py",
            (before, f"        {use}\n"+before),
            ("expert_alignment=self._expert_alignment(),",
             "expert_alignment=_aero.dispatch(self._expert_alignment()),"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    root = args.root.resolve()
    src = Path(importlib.util.find_spec("sglang").origin).resolve().parent
    if (importlib.metadata.version("sglang") != "1.0.1" or "site-packages" not in src.parts
            or root == HERE.parent or HERE.parent in root.parents):
        raise ValueError("Use the independent unmodified SGLang 1.0.1 environment and private storage")
    dest = root/"runtime/modern-aero"
    dest.mkdir(exist_ok=False)
    shutil.copytree(src, dest/"sglang", ignore=shutil.ignore_patterns("__pycache__"))
    patch(dest/"sglang")


if __name__ == "__main__":
    main()
