"""Apply the optional source-ordered normal-DeepEP reducer to a separate legacy overlay."""
import argparse
from pathlib import Path
import shutil
import re


MARKER='AERO_CANONICAL_MOE_SUM'


def replace_once(text,old,new):
    if text.count(old)!=1:
        raise ValueError('Unexpected pinned SGLang source anchor')
    return text.replace(old,new)


def patch(package):
    moe=package/'srt/layers/moe'
    runner=moe/'moe_runner/deep_gemm.py';dispatcher=moe/'token_dispatcher/deepep.py'
    runner_text=runner.read_text();dispatcher_text=dispatcher.read_text()
    if MARKER in runner_text or MARKER in dispatcher_text:
        if MARKER not in runner_text or MARKER not in dispatcher_text:
            raise ValueError('Partially installed canonical diagnostic')
        return
    start=runner_text.index('def post_permute_deep_gemm_to_deepep_normal(')
    next_definition=re.search(r"\n\n(?:def |@)",runner_text[start+1:])
    end=start+1+next_definition.start() if next_definition else len(runner_text)
    before,block,after=runner_text[:start],runner_text[start:end],runner_text[end:]
    anchor='    gather_out = torch.empty(\n'
    snippet='''    if __import__('os').getenv("AERO_CANONICAL_MOE_SUM") == "1":
        from sglang.srt.layers.moe.canonical_moe_reduce import SlotContributions
        return DeepEPNormalCombineInput(
            hidden_states=SlotContributions(hidden_states, topk_ids, output_index),
            topk_ids=topk_ids, topk_weights=topk_weights)

'''
    runner_text=before+replace_once(block,anchor,snippet+anchor)+after
    a=dispatcher_text.index('class _DeepEPDispatcherImplNormal(')
    b=dispatcher_text.index('class _DeepEPDispatcherImplLowLatency(',a)
    normal=dispatcher_text[a:b]
    anchor='        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids\n'
    normal=replace_once(normal,anchor,anchor+'''        if __import__('os').getenv("AERO_CANONICAL_MOE_SUM") == "1":
            self._canonical_source_weights = topk_weights
''')
    anchor='    def _combine_core(self, x: torch.Tensor, previous_event):\n        buffer = self._get_buffer()\n'
    if anchor+'        _deepep_precompile_tp_barrier()\n' in normal:
        anchor+='        _deepep_precompile_tp_barrier()\n'
    normal=replace_once(normal,anchor,anchor+'''        if __import__('os').getenv("AERO_CANONICAL_MOE_SUM") == "1":
            from sglang.srt.layers.moe.canonical_moe_reduce import SlotContributions, combine_slots
            if not isinstance(x, SlotContributions):
                raise RuntimeError("Canonical normal DeepEP expected per-slot contributions")
            weights = self._canonical_source_weights
            try:
                if not getattr(self, "_canonical_reported", False):
                    logger.info("[AERO-CANONICAL] source-ordered normal DeepEP per-slot combine enabled")
                    self._canonical_reported = True
                return combine_slots(buffer, self.handle, x, weights,
                    DeepEPConfig.get_instance().normal_combine_config, self.async_finish)
            finally:
                self._canonical_source_weights = None
''')
    dispatcher_text=dispatcher_text[:a]+normal+dispatcher_text[b:]
    compile(runner_text,str(runner),'exec');compile(dispatcher_text,str(dispatcher),'exec')
    shutil.copyfile(Path(__file__).with_name('canonical_moe_reduce.py'),moe/'canonical_moe_reduce.py')
    runner.write_text(runner_text);dispatcher.write_text(dispatcher_text)


def full_modern_byte_audit(package):
    hook=package/'srt/managers/pb_oeplb/modern.py'
    text=hook.read_text()
    marker='diagnostic = False  # Full policy; byte tracing remains an independent flag.'
    if marker in text:
        return
    text=replace_once(text,'diagnostic = os.getenv("AERO_VERIFY_MIGRATION_BYTES") == "1"',marker)
    compile(text,str(hook),'exec')
    hook.write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package',type=Path)
    p.add_argument('--full-modern-byte-audit',action='store_true')
    args=p.parse_args()
    patch(args.package)
    if args.full_modern_byte_audit:
        full_modern_byte_audit(args.package)
