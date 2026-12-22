"""Install the opt-in Qwen normal-DeepEP expert reader coverage hook in an isolated overlay."""
import argparse
from pathlib import Path


def patch(package):
    path=package/'srt/models/qwen3_moe.py'
    text=path.read_text()
    marker='AERO_READER_EVENT_HOOK'
    if marker in text:
        return
    start=text.index('    def forward_deepep(')
    end=text.index('    def op_gate(',start)
    block=text[start:end]
    anchor='        return final_hidden_states\n'
    if block.count(anchor)!=1:
        raise ValueError('Unexpected Qwen normal DeepEP forward structure')
    hook='''        # AERO_READER_EVENT_HOOK: DeepEP normal combine joins its comm event
        # on the current compute stream before the expert call returns.
        if _aero_reader_event_enabled:
            from sglang.srt.managers.pb_oeplb import get_pb_oeplb_controller
            controller = get_pb_oeplb_controller()
            if controller is not None:
                controller.mark_expert_reader_stream(self.layer_id)
'''
    block=block.replace(anchor,hook+anchor)
    text=text[:start]+block+text[end:]
    import_anchor='import torch\n'
    if text.count(import_anchor)!=1:
        raise ValueError('Unexpected Qwen torch import')
    text=text.replace(import_anchor,'import os as _aero_event_os\n'+import_anchor+
        '_aero_reader_event_enabled = _aero_event_os.getenv("AERO_FORWARD_EVENT") == "1"\n')
    compile(text,str(path),'exec')
    path.write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('package',type=Path)
    args=p.parse_args()
    patch(args.package)
