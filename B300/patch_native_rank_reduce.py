"""Install native original-rank gather and rank sum in a separate virtual overlay."""
import argparse
from pathlib import Path
import shutil


def replace(text,old,new):
    if text.count(old)!=1:raise ValueError(f'Unexpected native-rank hook anchor: {old[:80]}')
    return text.replace(old,new)


VIRTUAL_GROUPS='''                self._virtual_groups = virtual_groups(topk_ids,
                    metadata.physical_to_logical_map[self._virtual_layer_id],self.num_local_experts)
'''
GUARDED_VIRTUAL_GROUPS='''                if __import__('os').getenv("AERO_NATIVE_RANK_REDUCE") != "1":
                    self._virtual_groups = virtual_groups(topk_ids,
                        metadata.physical_to_logical_map[self._virtual_layer_id],self.num_local_experts)
                else:
                    self._virtual_groups = None
'''


def skip_unused_virtual_groups(package):
    """Native reconstruction consumes logical IDs, while pure virtual combine consumes groups."""
    dispatcher=package/'srt/layers/moe/token_dispatcher/deepep.py'
    if dispatcher.is_symlink():
        raise ValueError('The dispatcher must be an isolated file')
    text=dispatcher.read_text()
    if GUARDED_VIRTUAL_GROUPS not in text:
        text=replace(text,VIRTUAL_GROUPS,GUARDED_VIRTUAL_GROUPS)
        compile(text,str(dispatcher),'exec')
        dispatcher.write_text(text)


def patch(source,package):
    moe=package/'srt/layers/moe';canonical=moe/'canonical_moe_reduce.py';runner=moe/'moe_runner/deep_gemm.py';dispatcher=moe/'token_dispatcher/deepep.py'
    text=canonical.read_text();text=replace(text,'    output_index: torch.Tensor\n','    output_index: torch.Tensor\n    local_weights: torch.Tensor = None\n');compile(text,str(canonical),'exec');canonical.write_text(text)
    text=runner.read_text();text=replace(text,'SlotContributions(hidden_states, topk_ids, output_index),','SlotContributions(hidden_states, topk_ids, output_index, topk_weights),');compile(text,str(runner),'exec');runner.write_text(text)
    text=dispatcher.read_text()
    text=replace(text,VIRTUAL_GROUPS,GUARDED_VIRTUAL_GROUPS+'''                if __import__('os').getenv("AERO_NATIVE_RANK_REDUCE") == "1":
                    from sglang.srt.layers.moe.native_rank_reduce import logical_ids
                    table = metadata.physical_to_logical_map[self._virtual_layer_id]
                    self._native_logical_ids = logical_ids(topk_ids, table)
                    cpu_table = metadata.physical_to_logical_map_cpu[self._virtual_layer_id]
                    self._native_verify = (__import__('os').getenv("AERO_VERIFY_NATIVE_RANK") == "1"
                        and torch.equal(cpu_table,torch.arange(cpu_table.numel(),dtype=cpu_table.dtype)))
''')
    anchor='''                    return combine_virtual_slots(buffer,self.handle,x,weights,self._virtual_groups,
'''
    text=replace(text,anchor,'''                    if __import__('os').getenv("AERO_NATIVE_RANK_REDUCE") == "1":
                        from sglang.srt.layers.moe.native_rank_reduce import combine_native_rank
                        result,event = combine_native_rank(buffer,self.handle,x,weights,self._native_logical_ids,
                            self.group.rank(),self.group.size(),self.num_local_experts,
                            DeepEPConfig.get_instance().normal_combine_config,
                            self.async_finish,self.group,self._native_verify)
                        if not getattr(self,"_native_rank_reported",False):
                            logger.info("[AERO-NATIVE-RANK] layer=%d native original-rank reconstruction active verify=%d",self._virtual_layer_id,self._native_verify)
                            self._native_rank_reported=True
                        return result,event
'''+anchor)
    text=replace(text,'                self._virtual_groups = None\n','                self._virtual_groups = None\n                self._native_logical_ids = None\n                self._native_verify = False\n')
    compile(text,str(dispatcher),'exec');dispatcher.write_text(text)
    shutil.copyfile(source,moe/'native_rank_reduce.py')


def enable_native_direct(package, source):
    """Use the original gather/combine on layers whose original rank ownership is intact."""
    moe=package/'srt/layers/moe';dispatcher=moe/'token_dispatcher/deepep.py'
    text=dispatcher.read_text()
    if 'self._native_direct' not in text:
        anchor='                    cpu_table = metadata.physical_to_logical_map_cpu[self._virtual_layer_id]\n'
        text=replace(text,anchor,anchor+"""                    original_rank = torch.arange(cpu_table.numel(),dtype=cpu_table.dtype)//self.num_local_experts
                    self._native_direct = torch.equal(cpu_table//self.num_local_experts,original_rank)
""")
        old='                            self.async_finish,self.group,self._native_verify)'
        text=replace(text,old,'                            self.async_finish,self.group,self._native_verify,direct=self._native_direct)')
        text=replace(text,'                self._native_verify = False\n','                self._native_verify = False\n                self._native_direct = False\n')
        compile(text,str(dispatcher),'exec');dispatcher.write_text(text)
    shutil.copyfile(source,moe/'native_rank_reduce.py')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('package',type=Path)
    a=p.parse_args();patch(a.source,a.package)
