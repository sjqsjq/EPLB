"""Add bounded host-only scheduler and IPC clocks to an isolated round checkout."""
import argparse
from pathlib import Path
import shutil


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Unexpected trace patch anchor: {old[:80]}')
    return text.replace(old, new)


SCHEDULER = '''def _aero_first_wave_trace(fn):
    from functools import wraps

    @wraps(fn)
    def recorded(self, *args, **kwargs):
        if os.getenv("AERO_FIRST_WAVE_TRACE") != "1" or getattr(self, "forward_ct", 0) >= 160:
            return fn(self, *args, **kwargs)
        if not getattr(self, "_aero_clock_logged", False):
            logger.info("[AERO-HOST-CLOCK] perf_ns=%d wall_ns=%d", time.perf_counter_ns(), time.time_ns())
            self._aero_clock_logged = True
        begin = time.perf_counter_ns()
        result = fn(self, *args, **kwargs)
        end = time.perf_counter_ns()
        if fn.__name__ == "recv_requests" and not result:
            return result
        if fn.__name__ == "process_input_requests" and (not args or not args[0]):
            return result
        if fn.__name__ == "get_next_batch_to_run" and result is None:
            return result
        logger.info("[AERO-SCHED-TRACE] op=%s forward=%d begin_ns=%d end_ns=%d queue=%d idle_calls=%d",
                    fn.__name__, getattr(self, "forward_ct", 0), begin, end, len(getattr(self, "waiting_queue", [])),
                    getattr(self, "_aero_idle_calls", 0))
        return result
    return recorded


'''


def patch(code, package):
    scheduler = package/'srt/managers/scheduler.py'
    text = scheduler.read_text()
    text = replace_once(text,'class Scheduler(\n',SCHEDULER+'class Scheduler(\n')
    for name in ('recv_requests','process_input_requests','get_next_batch_to_run','run_batch','process_batch_result'):
        anchor = f'    def {name}('
        text = replace_once(text,anchor,'    @_aero_first_wave_trace\n'+anchor)
    # Count actual invocations of the idle routine in both supported scheduler loops.
    begin, end = text.index('    def event_loop_normal('), text.index('    def recv_limit_reached(')
    block = text[begin:end]
    anchor = '                self.self_check_during_idle()'
    if block.count(anchor) != 2:
        raise ValueError('Unexpected scheduler idle paths')
    block = block.replace(anchor,'                if self.forward_ct < 160:\n'
                                 '                    self._aero_idle_calls = getattr(self, "_aero_idle_calls", 0) + 1\n'+anchor)
    text = text[:begin]+block+text[end:]
    compile(text,str(scheduler),'exec'); scheduler.write_text(text)

    source = code/'OEPLB/src'
    swap = source/'async_swapper.py'
    text = swap.read_text()
    anchor = '        return _StagedPlan(plan, pointer, peers, buffer, receives, sends, done, error,\n'
    text = replace_once(text,anchor,'        if os.getenv("AERO_FIRST_WAVE_TRACE") == "1":\n'
                        '            logger.info("[AERO-MIGRATION-TRACE] op=stage begin_ns=%d end_ns=%d",\n'
                        '                        int(stage_start*1e9), time.perf_counter_ns())\n'+anchor)
    anchor = '        return pending.plan\n'
    text = replace_once(text,anchor,'        if os.getenv("AERO_FIRST_WAVE_TRACE") == "1":\n'
                        '            logger.info("[AERO-MIGRATION-TRACE] op=install begin_ns=%d end_ns=%d",\n'
                        '                        int(wait_start*1e9), time.perf_counter_ns())\n'+anchor)
    compile(text,str(swap),'exec'); swap.write_text(text)
    controller = source/'controller.py'; text=controller.read_text()
    text = replace_once(text,'import logging\n','import logging\nimport os\n')
    anchor = '        commit_s = commit_end - start\n'
    text = replace_once(text,anchor,anchor+'        if os.getenv("AERO_FIRST_WAVE_TRACE") == "1":\n'
                        '            logger.info("[AERO-MIGRATION-TRACE] op=commit begin_ns=%d end_ns=%d",\n'
                        '                        int(start*1e9), int(commit_end*1e9))\n')
    # The first two real policy windows distinguish route reduction, readback,
    # live view validation and the planner. No synthetic routing or GPU fence.
    begin=text.index('    def _evaluate_aero_window(')
    end=text.index('    def _update_sensitivity_calibration(',begin)
    window=text[begin:end]
    anchor='        self.window_count += 1\n'
    window=replace_once(window,anchor,anchor+'''        phase_enabled = os.getenv("AERO_WINDOW_PHASE_TRACE") == "1" and self.window_count <= 2
        phase_begin = time.perf_counter_ns()

        def phase(name):
            nonlocal phase_begin
            if phase_enabled:
                now = time.perf_counter_ns()
                logger.info("[AERO-WINDOW-TRACE] window=%d op=%s begin_ns=%d end_ns=%d",
                            self.window_count, name, phase_begin, now)
                phase_begin = time.perf_counter_ns()

''')
    for anchor,name in (('        raw, padded = self._load_snapshot()\n','route_flush'),
                        ('        samples, blocks = self._padding_work.take_window_metadata()\n','metadata_readback'),
                        ('        work = padded.cpu().numpy()\n','logical_readback'),
                        ('        self._sample_interval = self._aero.sample_interval\n','headroom_policy'),
                        ('        self._clear_loads()\n','clear_counts')):
        window=replace_once(window,anchor,anchor+f'        phase("{name}")\n')
    anchor='            errors = self.async_executor.ipc.gather(error)\n'
    weight_start=window.index('        if getattr(self, "_qwen_fp8", False)')
    left,right=window[:weight_start],window[weight_start:]
    right=replace_once(right,anchor,'            phase("live_weight_views")\n'+anchor+'            phase("weight_rendezvous")\n')
    window=left+right
    anchor='        stats = compute_headroom(work, self.ep_size, blocks)\n'
    window=replace_once(window,anchor,'        phase("audit_remainder")\n'+anchor)
    anchor='        self._clear_loads()\n'
    window=replace_once(window,anchor,'        phase("search")\n'+anchor)
    text=text[:begin]+window+text[end:]
    begin=text.index('    def on_forward_pass_end(')
    end=text.index('    def _evaluate_aero_window(',begin)
    forward=text[begin:end]
    anchor='        if not self._forward_started:\n'
    forward=replace_once(forward,anchor,'''        trace_end = os.getenv("AERO_WINDOW_PHASE_TRACE") == "1" and self.window_count < 2
        if trace_end:
            forward_end_entry = time.perf_counter_ns()
'''+anchor)
    anchor='        self._finish_route_sample()\n'
    forward=replace_once(forward,anchor,'''        if trace_end:
            finish_begin = time.perf_counter_ns()
            chunk_before = self._padding_work._count
            sample_sealed = self._seal_sample
'''+anchor+'''        if trace_end:
            logger.info("[AERO-FORWARD-END] window=%d forward=%d entry_ns=%d begin_ns=%d end_ns=%d chunk_before=%d chunk_after=%d sealed=%d",
                        self.window_count+1,self._forward_id+1,forward_end_entry,finish_begin,time.perf_counter_ns(),
                        chunk_before,self._padding_work._count,int(sample_sealed))
''')
    text=text[:begin]+forward+text[end:]
    compile(text,str(controller),'exec'); controller.write_text(text)
    padding=source/'padding_work.py';text=padding.read_text()
    text=replace_once(text,'import math\n','import math\nimport logging\nimport os\nimport time\n')
    begin=text.index('    def _reduce_chunk(');end=text.index('    def flush_counts(',begin)
    chunk=text[begin:end]
    anchor='        message = self._buffer[:self._count]\n'
    chunk=replace_once(chunk,anchor,'''        trace_chunk = os.getenv("AERO_WINDOW_PHASE_TRACE") == "1" and getattr(self,"_trace_chunks",0) < 2
        if trace_chunk:
            self._trace_chunks = getattr(self,"_trace_chunks",0)+1
            chunk_begin = time.perf_counter_ns()
            count = self._count
            collective_begin = collective_end = 0
            backend,group_kind,members = "none","none",[]
'''+anchor)
    anchor='            dist.all_reduce(message, group=self._group)\n'
    chunk=replace_once(chunk,anchor,'''            if trace_chunk:
                group = self._group if self._group is not None else dist.group.WORLD
                backend = dist.get_backend(group)
                group_kind = "world" if group is dist.group.WORLD else "custom"
                members = dist.get_process_group_ranks(group)
                collective_begin = time.perf_counter_ns()
'''+anchor+'''            if trace_chunk:
                collective_end = time.perf_counter_ns()
''')
    anchor='        self._count = 0\n'
    chunk=replace_once(chunk,anchor,anchor+'''        if trace_chunk:
            logging.getLogger(__name__).info(
                "[AERO-ROUTE-CHUNK] chunk=%d count=%d elements=%d begin_ns=%d end_ns=%d collective_begin_ns=%d collective_end_ns=%d backend=%s group=%s members=%s",
                self._trace_chunks,count,message.numel(),chunk_begin,time.perf_counter_ns(),collective_begin,collective_end,
                backend,group_kind,",".join(map(str,members)) or "-")
''')
    text=text[:begin]+chunk+text[end:]
    compile(text,str(padding),'exec');padding.write_text(text)
    for file in (swap, controller, padding):
        shutil.copyfile(file,package/'srt/managers/pb_oeplb'/file.name)

    client=code/'B300/client.py'; text=client.read_text()
    text=replace_once(text,'                start = time.perf_counter()\n',
                      '                start_perf_ns = time.perf_counter_ns()\n                start = start_perf_ns / 1e9\n')
    text=replace_once(text,'dict(start_unix_ns=start_ns,\n','dict(start_unix_ns=start_ns, start_perf_ns=start_perf_ns,\n')
    compile(text,str(client),'exec');client.write_text(text)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('code',type=Path)
    parser.add_argument('package',type=Path)
    args=parser.parse_args();patch(args.code,args.package)
