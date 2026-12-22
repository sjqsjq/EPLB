"""Check the isolated startup probe against subsequent real route accounting."""
from datetime import timedelta
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'OEPLB'))
from src.padding_work import PaddingWorkAccumulator


def check_rank(rank, rendezvous):
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    try:
        template = torch.zeros((1, 2), dtype=torch.long)
        prepared = PaddingWorkAccumulator(template, 4, replicated_routes=False,
                                          chunk_size=2, track_metadata=True)
        control = PaddingWorkAccumulator(template, 4, replicated_routes=False,
                                         chunk_size=2, track_metadata=True)
        with patch.object(dist, 'all_reduce', wraps=dist.all_reduce) as summed:
            prepared.prepare_route_reduce(2)
            assert summed.call_count == 2
            assert all(call.args[0].shape == (2, 3) for call in summed.call_args_list)
        assert prepared._count == 0 and not prepared._valid
        torch.testing.assert_close(prepared._buffer, control._buffer)
        torch.testing.assert_close(prepared._totals, control._totals)
        for accumulator in (prepared, control):
            for counts in ([3, 1], [rank, 5], [2, 0]):
                accumulator.current.copy_(torch.tensor([counts]))
                accumulator.finish_forward()
        for measured, expected in zip(prepared.flush_counts(), control.flush_counts()):
            torch.testing.assert_close(measured, expected)
        assert prepared.take_window_metadata() == control.take_window_metadata()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(check_rank, args=(f'file://{directory}/rendezvous',), nprocs=2)
    print('Startup SUM leaves real route accounting unchanged on two ranks')
