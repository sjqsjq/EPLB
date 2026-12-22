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
    compile(text,str(controller),'exec'); controller.write_text(text)
    for file in (swap, controller):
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
