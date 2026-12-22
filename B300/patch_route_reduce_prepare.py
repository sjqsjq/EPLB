"""Add a startup-only route SUM probe to an isolated first-window trace overlay."""
import argparse
from pathlib import Path
import shutil

if __package__:
    from .patch_first_wave_trace import replace_once
else:
    from patch_first_wave_trace import replace_once


METHOD = '''    def prepare_route_reduce(self, rows):
        """Exercise the real SUM shape on zeros before collecting any routes."""
        if not self._distributed or self._replicated:
            raise ValueError("Route reduction preparation requires scattered distributed routing")
        if not 1 <= rows <= self._buffer.shape[0] or self._count or self._valid:
            raise ValueError("Preparation requires an empty accumulator and a valid message size")
        message = self._buffer[:rows]
        group = self._group if self._group is not None else dist.group.WORLD
        begin = time.perf_counter_ns()
        dist.all_reduce(message, group=self._group)
        first_end = time.perf_counter_ns()
        dist.all_reduce(message, group=self._group)
        second_end = time.perf_counter_ns()
        # Validate the startup-only operation before a real sample can use the buffer.
        if (torch.count_nonzero(message) + torch.count_nonzero(self._totals)).item():
            raise RuntimeError("Zero route reduction preparation changed the accumulator")
        end = time.perf_counter_ns()
        logging.getLogger(__name__).info(
            "[AERO-ROUTE-PREPARE] rows=%d elements=%d backend=%s group=%s members=%s first_host_ms=%.6f second_host_ms=%.6f verify_host_ms=%.6f total_host_ms=%.6f zero_verified=1 samples=0 totals_zero=1",
            rows, message.numel(), dist.get_backend(group),
            "world" if group is dist.group.WORLD else "custom",
            ",".join(map(str, dist.get_process_group_ranks(group))),
            (first_end - begin) / 1e6, (second_end - first_end) / 1e6,
            (end - second_end) / 1e6, (end - begin) / 1e6,
        )

'''

CALL = '''            prepare_rows = int(os.environ.get("AERO_ROUTE_REDUCE_PREPARE_ROWS", "0"))
            if prepare_rows:
                self._padding_work.prepare_route_reduce(prepare_rows)
'''


def patch(code, package):
    source = code / 'OEPLB/src'
    padding = source / 'padding_work.py'
    controller = source / 'controller.py'
    text = padding.read_text()
    if 'AERO-ROUTE-CHUNK' not in text:
        raise ValueError('Apply the first-window trace before the startup probe')
    anchor = '    @property\n    def current(self):'
    updated = replace_once(text, anchor, METHOD + anchor)
    compile(updated, str(padding), 'exec')
    other = controller.read_text()
    anchor = '            self._padded_load = torch.zeros_like(self.load)'
    updated_controller = replace_once(other, anchor, CALL + anchor)
    compile(updated_controller, str(controller), 'exec')
    padding.write_text(updated)
    controller.write_text(updated_controller)
    for path in (padding, controller):
        shutil.copyfile(path, package / 'srt/managers/pb_oeplb' / path.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('code', type=Path)
    parser.add_argument('package', type=Path)
    args = parser.parse_args()
    patch(args.code, args.package)
