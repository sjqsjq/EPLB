"""Install an isolated opt-in Qwen/DeepEP layer replay hook."""
import argparse
from pathlib import Path
import shutil


def one(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f'Unexpected layer replay patch anchor: {old[:90]}')
    return text.replace(old,new)


def patch(code, package):
    models=package/'srt/models'
    model=models/'qwen3_moe.py'
    text=model.read_text()
    old='''        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )
        return final_hidden_states
'''
    new='''        import os
        if os.environ.get("B300_NEAR_LAYER_DIR"):
            from sglang.srt.models.b300_near_layer_hooks import replay
            return replay(self, hidden_states, topk_output, forward_batch)
'''+old
    text=one(text,old,new)
    compile(text,str(model),'exec');model.write_text(text)
    dispatcher=package/'srt/layers/moe/token_dispatcher/deepep.py'
    text=dispatcher.read_text()
    old='''        get_global_expert_distribution_recorder().on_deepep_dispatch_normal(
'''
    new='''        import os
        if os.environ.get("B300_NEAR_LAYER_DIR"):
            from sglang.srt.models.b300_near_layer_hooks import received
            received(num_recv_tokens_per_expert)
'''+old
    text=one(text,old,new)
    compile(text,str(dispatcher),'exec');dispatcher.write_text(text)
    shutil.copyfile(code/'B300/near_layer_hooks.py',models/'b300_near_layer_hooks.py')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('code',type=Path);p.add_argument('package',type=Path)
    a=p.parse_args();patch(a.code,a.package)
