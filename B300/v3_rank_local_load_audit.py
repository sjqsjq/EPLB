"""Install a load-time-only byte verification for rank-local V3 weight and scale copies."""
from pathlib import Path


def patch(path: Path):
    code=path.read_text()
    anchor='logger = logging.getLogger(__name__)\n'
    if code.count(anchor)!=1:raise ValueError('Unexpected legacy MoE logger anchor')
    helper='''logger = logging.getLogger(__name__)

# The diagnostic is active only for selected rank-local logical expert loads.
# The actual weight loader may use concurrent host threads.
import threading as _local076_threading
_local076_context = _local076_threading.local()


def _local076_verify_copy(expert_data, loaded_weight):
    context = getattr(_local076_context, 'value', None)
    if context is None:
        return
    expected = loaded_weight.to(device=expert_data.device, dtype=expert_data.dtype)
    if expert_data.shape != expected.shape or not torch.equal(
        expert_data.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    ):
        raise RuntimeError('Rank-local static copied expert weight or scale differs from loaded shard')
    layer, logical, physical, shard, kind = context
    logger.info('[B300-LOCAL076-LOAD] layer=%d logical=%d physical=%d shard=%s kind=%s bytes=%d',
                layer, logical, physical, shard, kind, expert_data.numel() * expert_data.element_size())
'''
    code=code.replace(anchor,helper)
    anchor='''        for physical_expert_id in physical_expert_ids:
            self._weight_loader_physical(
                param=param,
                loaded_weight=loaded_weight,
                weight_name=weight_name,
                shard_id=shard_id,
                expert_id=physical_expert_id,
            )'''
    replacement='''        for physical_expert_id in physical_expert_ids:
            moved_local = (expert_id < 256 and physical_expert_id != expert_id
                           and expert_id // 32 == self.moe_ep_rank
                           and physical_expert_id // 32 == self.moe_ep_rank
                           and 'weight' in weight_name)
            if moved_local:
                kind = 'scale' if 'scale' in weight_name else 'weight'
                _local076_context.value = (self.layer_id, expert_id, physical_expert_id, shard_id, kind)
            try:
                self._weight_loader_physical(
                    param=param,
                    loaded_weight=loaded_weight,
                    weight_name=weight_name,
                    shard_id=shard_id,
                    expert_id=physical_expert_id,
                )
            finally:
                _local076_context.value = None'''
    if code.count(anchor)!=1:raise ValueError('Unexpected actual logical-to-physical load anchor')
    code=code.replace(anchor,replacement)
    lines=code.splitlines(keepends=True);count=0;result=[]
    for line in lines:
        result.append(line)
        if line.strip()=='expert_data.copy_(loaded_weight)':
            indent=line[:len(line)-len(line.lstrip())];result.append(indent+'_local076_verify_copy(expert_data, loaded_weight)\n');count+=1
    if count!=4:raise ValueError('Unexpected actual expert copy paths')
    code=''.join(result);compile(code,str(path),'exec');path.write_text(code)
