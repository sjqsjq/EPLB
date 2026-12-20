"""Add pure-Prefill metadata to a separate native recorder source copy."""
import argparse
from pathlib import Path


def patch(package):
    path = Path(package) / "srt/eplb/expert_distribution.py"
    text = path.read_text()
    marker = '"capture_extend_tokens": int(forward_batch.extend_num_tokens or 0),'
    if marker in text:
        return
    start = '''        for gatherer_key, gatherer in self._single_pass_gatherers.items():
            gatherer.reset()
            gatherer.on_forward_pass_start(forward_batch)
'''
    metadata = '''        self._capture_forward = {
            "capture_mode": forward_batch.forward_mode.name,
            "capture_tokens": int(forward_batch.num_token_non_padded_cpu or 0),
            "capture_extend_tokens": int(forward_batch.extend_num_tokens or 0),
        }
'''
    # SGLang 1.0.1 counts real tokens across attention TP before sharding.
    # Only with one attention-TP rank per DP slice is that a per-rank count.
    info = Path(package) / "srt/model_executor/forward_batch_info.py"
    if "global_num_token_non_padded_cpu:" in info.read_text():
        metadata = """        from sglang.srt.runtime_context import get_parallel
        parallel = get_parallel()
        if (parallel.tp_size, parallel.attn_dp_size, parallel.attn_tp_size,
                parallel.attn_cp_size, parallel.moe_ep_size) != (8, 8, 1, 1, 8):
            raise RuntimeError("native recorder requires unique DP8 inputs and EP8")
        if forward_batch.global_num_token_non_padded_cpu is None:
            raise RuntimeError("missing real token count")
""" + metadata.replace("forward_batch.num_token_non_padded_cpu",
                       "forward_batch.global_num_token_non_padded_cpu")
    end = '            single_pass_data = gatherer.collect()\n'
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError("recorder source has changed; inspect the actual forward and padding metadata")
    text = text.replace(start, metadata + start).replace(
        end, end + '            single_pass_data.update(self._capture_forward)\n')
    compile(text, str(path), "exec")
    path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-package", type=Path, required=True,
                        help="independent native capture copy of the sglang package")
    patch(parser.parse_args().sglang_package)
