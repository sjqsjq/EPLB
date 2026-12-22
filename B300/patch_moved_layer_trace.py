"""Install full actual moved-layer operands only in the isolated GLM diagnostic overlay."""
from pathlib import Path
import shutil


def replace(text,old,new):
    if text.count(old)!=1:raise ValueError(f'Unexpected GLM moved-layer anchor {old[:80]}')
    return text.replace(old,new)


def patch(runtime,here):
    srt=runtime/'sglang/srt';helper=srt/'managers/pb_oeplb/moved_layer_trace.py'
    shutil.copyfile(here/'model_moved_layer_trace.py',helper)
    shutil.copyfile(here/'model_fixed_cohort_hooks.py',helper.with_name('cohort_trace.py'))
    shutil.copyfile(here/'native_rank_reduce.py',srt/'layers/moe/native_rank_reduce.py')
    hook=helper.with_name('modern.py');text=hook.read_text()
    use='from sglang.srt.managers.pb_oeplb import moved_layer_trace as _moved'
    if 'moved_layer_trace as _moved' not in text:
        old='        if ctrl.total_swaps == 0:\n            tensors = executor._get_routed_weights()[op.layer_id]'
        text=replace(text,old,'        if ctrl.total_swaps == 0:\n            '+use+'\n            _moved.record_plan(op)\n            tensors = executor._get_routed_weights()[op.layer_id]')
        compile(text,str(hook),'exec');hook.write_text(text)
    dispatcher=srt/'layers/moe/token_dispatcher/deepep.py';text=dispatcher.read_text()
    if 'moved_layer_trace as _moved' not in text:
        start=text.index('class _DeepEPDispatcherImplNormal(');end=text.index('class _DeepEPDispatcherImplLowLatency',start)
        normal=text[start:end]
        anchor='        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids\n'
        normal=replace(normal,anchor,anchor+'        '+use+'\n        _moved.inputs(_moved.trace.current_layer,hidden_states,topk_ids,topk_weights)\n')
        old='                            self.async_finish,self.group,self._native_verify,direct=self._native_direct)'
        normal=replace(normal,old,'                            self.async_finish,self.group,self._native_verify,direct=self._native_direct,\n                            observer=_moved.observer(self._virtual_layer_id,x))')
        old='        buffer = self._get_buffer()\n        _deepep_precompile_tp_barrier()\n        if __import__(\'os\').getenv("AERO_CANONICAL_MOE_SUM") == "1":'
        normal=replace(normal,old,'        '+use+'\n'+old)
        old='        return combined_x, event\n'
        normal=replace(normal,old,'        if _moved.target(_moved.trace.current_layer):\n            if self.async_finish:event.current_stream_wait()\n            _moved.native_combined(_moved.trace.current_layer,combined_x)\n'+old)
        text=text[:start]+normal+text[end:];compile(text,str(dispatcher),'exec');dispatcher.write_text(text)
    runner=srt/'layers/moe/moe_runner/deep_gemm.py';text=runner.read_text()
    if 'moved_layer_trace as _moved' not in text:
        old='    ep_gather(hidden_states, topk_ids, topk_weights, output_index, gather_out)\n\n    return DeepEPNormalCombineInput('
        text=replace(text,old,'    ep_gather(hidden_states, topk_ids, topk_weights, output_index, gather_out)\n    '+use+'\n    _moved.native_local(_moved.trace.current_layer,hidden_states,topk_ids,topk_weights,output_index,gather_out)\n\n    return DeepEPNormalCombineInput(')
        compile(text,str(runner),'exec');runner.write_text(text)
