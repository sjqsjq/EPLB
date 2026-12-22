"""Apply startup-only route preparation after KV allocation, without tracing."""
import argparse
from pathlib import Path
import shutil

from patch_first_wave_trace import replace_once
from patch_route_reduce_prepare import METHOD

CONTROLLER = '''    def prepare_route_after_kv(self, rows):
        if self._forward_id or self.window_count or self._forward_started or self._unflushed_samples:
            raise RuntimeError("Route preparation must precede every sampled forward")
        if self._padding_work is None or self._padding_work._count:
            raise RuntimeError("Route preparation requires an empty padding accumulator")
        from sglang.srt.distributed.parallel_state import get_world_group
        free, _ = torch.cuda.mem_get_info()
        all_free = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(all_free, free, group=get_world_group().cpu_group)
        # Keep the configured staging capacity and room for the observed first
        # collective's runtime allocations. Fail consistently across ranks.
        required = (self.cfg.migration_staging_mib + 2048) * 1024**2
        if rows and min(all_free) < required:
            raise RuntimeError("Insufficient post-KV memory for route preparation")
        if rows:
            self._padding_work.prepare_route_reduce(rows)
        after, _ = torch.cuda.mem_get_info()
        logger.info("[AERO-ROUTE-AFTER-KV] rows=%d free_before_mib=%.3f free_after_mib=%.3f forward=%d window=%d samples=%d",
                    rows, free/1024**2, after/1024**2, self._forward_id, self.window_count, self._padding_work._count)

'''

CALL = '''        prepare_rows = os.getenv("AERO_LATE_ROUTE_PREPARE_ROWS")
        if prepare_rows is not None and self.pb_oeplb_controller is not None:
            self.pb_oeplb_controller.prepare_route_after_kv(int(prepare_rows))
'''


def patch(code, package):
    source=code/'OEPLB/src'
    padding=source/'padding_work.py'
    text=replace_once(padding.read_text(),'import math\n','import math\nimport logging\nimport time\n')
    anchor='    @property\n    def current(self):'
    updated=replace_once(text,anchor,METHOD+anchor)
    controller=source/'controller.py'
    anchor='    def on_forward_pass_start(self, forward_batch):'
    updated_controller=replace_once(controller.read_text(),anchor,CONTROLLER+anchor)
    runner=package/'srt/model_executor/model_runner.py'
    anchor='''        self.init_memory_pool(
            min_per_gpu_memory,
            server_args.max_running_requests,
            server_args.max_total_tokens,
        )
'''
    updated_runner=replace_once(runner.read_text(),anchor,anchor+CALL)
    for path,value in ((padding,updated),(controller,updated_controller),(runner,updated_runner)):
        compile(value,str(path),'exec')
        path.write_text(value)
    for path in (padding,controller):
        shutil.copyfile(path,package/'srt/managers/pb_oeplb'/path.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('code',type=Path)
    parser.add_argument('package',type=Path)
    args=parser.parse_args(); patch(args.code,args.package)
