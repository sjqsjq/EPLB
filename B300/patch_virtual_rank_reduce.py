"""Install the optional original-rank grouping in a separate canonical overlay."""
import argparse
import ast
from pathlib import Path
import shutil

if __package__:
    from .patch_canonical_moe_reduce import replace_once
else:
    from patch_canonical_moe_reduce import replace_once


def patch(package):
    moe=package/'srt/layers/moe'
    layer=moe/'fused_moe_triton/layer.py';dispatcher=moe/'token_dispatcher/deepep.py'
    source=layer.read_text(); tree=ast.parse(source)
    anchors=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
             and isinstance(n.value.func,ast.Name) and n.value.func.id=='create_moe_dispatcher'
             and any(isinstance(t,ast.Attribute) and t.attr=='dispatcher' for t in n.targets)]
    if len(anchors)!=1:
        raise ValueError('Unexpected dispatcher construction')
    lines=source.splitlines(keepends=True)
    lines.insert(anchors[0].end_lineno,'''        if __import__('os').getenv("AERO_VIRTUAL_RANK_SUM") == "1":
            for inner in self.dispatcher._inners:
                normal = getattr(inner, "_normal_dispatcher", None)
                if normal is None or self.moe_runner_config.layer_id is None:
                    raise ValueError("Virtual rank diagnostic requires a known normal DeepEP layer")
                normal._virtual_layer_id = self.moe_runner_config.layer_id
''')
    source=''.join(lines)
    text=dispatcher.read_text()
    anchor='            self._canonical_source_weights = topk_weights\n'
    text=replace_once(text,anchor,anchor+'''            if __import__('os').getenv("AERO_VIRTUAL_RANK_SUM") == "1":
                from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
                from sglang.srt.layers.moe.virtual_rank_reduce import virtual_groups
                metadata = get_global_expert_location_metadata()
                if metadata is None or self.num_experts != self.num_local_experts * self.group.size():
                    raise ValueError("Virtual rank diagnostic requires a live one-copy map")
                self._virtual_groups = virtual_groups(topk_ids,
                    metadata.physical_to_logical_map[self._virtual_layer_id],self.num_local_experts)
''')
    anchor='                return combine_slots(buffer, self.handle, x, weights,\n'
    text=replace_once(text,anchor,'''                if __import__('os').getenv("AERO_VIRTUAL_RANK_SUM") == "1":
                    from sglang.srt.layers.moe.virtual_rank_reduce import combine_virtual_slots
                    if not getattr(self, "_virtual_reported", False):
                        logger.info("[AERO-VIRTUAL-RANK] layer=%d active original logical rank rounding", self._virtual_layer_id)
                        self._virtual_reported = True
                    return combine_virtual_slots(buffer,self.handle,x,weights,self._virtual_groups,
                        DeepEPConfig.get_instance().normal_combine_config,self.async_finish,self.group.size())
'''+anchor)
    anchor='                self._canonical_source_weights = None\n'
    text=replace_once(text,anchor,anchor+'                self._virtual_groups = None\n')
    compile(source,str(layer),'exec');compile(text,str(dispatcher),'exec')
    shutil.copyfile(Path(__file__).with_name('virtual_rank_reduce.py'),moe/'virtual_rank_reduce.py')
    layer.write_text(source);dispatcher.write_text(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('package',type=Path)
    args=parser.parse_args();patch(args.package)
