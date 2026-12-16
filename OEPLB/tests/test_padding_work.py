from datetime import timedelta
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.padding_work import PaddingWorkAccumulator


def check_padding_on_two_ranks(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        template = torch.zeros((1, 2), dtype=torch.long)
        stats = PaddingWorkAccumulator(template, 4, replicated_routes=False, chunk_size=2)
        # Rank 0 is idle on the second sample. The third sample exercises the
        # partial chunk at flush. Counts of three from two senders cost eight.
        samples = [[[3, 0]], [[1, 0] if rank == 1 else [0, 0]], [[1, 5]]]
        for sample in samples:
            stats.current.copy_(torch.tensor(sample))
            stats.finish_forward()
        torch.testing.assert_close(stats.flush(), torch.tensor([[16, 12]]))
        torch.testing.assert_close(stats.flush(), template)

        # Two top-k assignments for each input. Both local prefill fragments
        # are below the 32-input cutoff, yet 1+31 meets it globally. A second
        # step has 31 eligible inputs and many assignments, so contributes zero.
        stats = PaddingWorkAccumulator(template, 8, replicated_routes=False, min_tokens=32,
                                       track_metadata=True)
        for n in ([1, 0] if rank == 0 else [31, 31]):
            stats.current.fill_(n)
            stats.finish_forward(valid_tokens=n)
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as summed:
            raw, padded = stats.flush_counts()
            assert summed.call_count == 1
        torch.testing.assert_close(raw, torch.tensor([[32, 32]]))
        torch.testing.assert_close(padded, torch.tensor([[32, 32]]))
        assert stats.take_window_metadata() == (1, [8])

        # The first and third samples have disjoint owners. Both owners are
        # active in the second sample; count it once, even across two flushes.
        stats = PaddingWorkAccumulator(template, None, replicated_routes=True,
                                       track_metadata=True)
        for i, row in enumerate(([1, 0], [1, 1], [0, 1], [0, 0])):
            stats.current.copy_(torch.tensor([row]))
            stats.set_block_size(0, 12 if rank == 0 else 8)
            stats.finish_forward()
            if i == 0:
                stats.flush_counts()
        stats.flush_counts()
        assert stats.take_window_metadata() == (3, [4])
        assert stats.take_window_metadata() == (0, [1])

        # Use the physical owner's slots even if a different TP router would
        # assign more tokens to that expert. Each owner uses its kernel's tile.
        stats = PaddingWorkAccumulator(template, None, replicated_routes=True, chunk_size=2)
        stats.current.copy_(torch.tensor([[3, 7] if rank == 0 else [11, 5]]))
        stats.set_block_size(0, 4 if rank == 0 else 8)
        stats.finish_forward()
        stats.current.copy_(torch.tensor([[1, 1]]))
        stats.set_block_size(0, 2)
        stats.finish_forward()
        torch.testing.assert_close(stats.flush(), torch.tensor([[6, 10]]))

        # Local ID 0 addresses physical slot 0 on rank 0, slot 1 on rank 1.
        # After draining a partial chunk, the next sample must start empty.
        stats.current.fill_(3)
        stats.add_chunk(0, torch.tensor([0, 0, -1]), 8 if rank == 1 else 4)
        stats.add_chunk(0, torch.tensor([0]), 2)
        stats.finish_forward()
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as summed:
            raw, padded = stats.flush_counts()
            assert summed.call_count == 1
        torch.testing.assert_close(raw, torch.tensor([[3, 3]]))
        torch.testing.assert_close(padded, torch.tensor([[6, 10]]))
        torch.testing.assert_close(stats.current, template)

        # Both ranks see a missing callback reported by just one owner.
        stats.current.fill_(1)
        if rank == 0:
            stats.set_block_size(0, 4)
        stats.finish_forward()
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "Missing kernel alignment"):
            stats.flush()
    finally:
        dist.destroy_process_group()


class PaddingWorkTest(unittest.TestCase):
    def test_window_metadata_spans_flushes_and_ignores_filtered_tiles(self):
        template = torch.zeros((3, 2), dtype=torch.long)
        stats = PaddingWorkAccumulator(template, None, replicated_routes=True,
                                       min_tokens=3, track_metadata=True, chunk_size=2)
        stats.current[0, 0] = 2
        stats.add_chunk(0, torch.tensor([0, 0]), 3)
        stats.finish_forward(valid_tokens=2)
        stats.current[0, 0] = 3
        stats.current[1, 1] = 3
        stats.add_chunk(0, torch.tensor([0]), 16)
        stats.add_chunk(0, torch.tensor([0, 0]), 24)
        stats.set_block_size(1, 12)
        stats.finish_forward(valid_tokens=3)
        _, work = stats.flush_counts()
        torch.testing.assert_close(work, torch.tensor([[40, 0], [0, 12], [0, 0]]))
        stats.current[0, 0] = 3
        stats.set_block_size(0, 12)
        stats.finish_forward(valid_tokens=3)
        stats.flush_counts()
        self.assertEqual(stats.take_window_metadata(), (2, [4, 12, 1]))
        self.assertEqual(stats.take_window_metadata(), (0, [1, 1, 1]))

    def test_fixed_metadata_after_filter_and_per_sample_not_per_layer(self):
        template = torch.zeros((3, 2), dtype=torch.long)
        stats = PaddingWorkAccumulator(template, 8, replicated_routes=False,
                                       min_tokens=4, track_metadata=True)
        for valid, count in [(3, 100), (4, 0), (4, 4), (6, 6)]:
            stats.current[:2, 0] = count
            stats.finish_forward(valid_tokens=valid)
        stats.flush_counts()
        self.assertEqual(stats.take_window_metadata(), (2, [8, 8, 8]))
        self.assertEqual(stats.take_window_metadata(), (0, [8, 8, 8]))

    def test_round_each_forward_before_summing(self):
        raw = torch.zeros((2, 3), dtype=torch.long)
        stats = PaddingWorkAccumulator(raw, 8, replicated_routes=False, chunk_size=2)
        for sample in ([[0, 7, 8], [0, 0, 0]], [[0, 1, 9], [2, 2, 2]]):
            stats.current.copy_(torch.tensor(sample))
            raw.add_(stats.current)
            stats.finish_forward()
        torch.testing.assert_close(stats.flush(), torch.tensor([[0, 16, 24], [8, 8, 8]]))
        torch.testing.assert_close(raw, torch.tensor([[0, 8, 17], [2, 2, 2]]))
        torch.testing.assert_close(stats.current, torch.zeros_like(raw))

    def test_dynamic_alignment_and_empty_layers(self):
        template = torch.zeros((2, 3), dtype=torch.long)
        stats = PaddingWorkAccumulator(template, None, replicated_routes=True)
        stats.finish_forward()  # No alignment callback for an idle sample.
        stats.current[1] = torch.tensor([0, 7, 8])
        stats.set_block_size(1, 4)
        stats.finish_forward()
        stats.current[1] = torch.tensor([0, 1, 9])
        stats.set_block_size(1, 16)
        stats.finish_forward()
        torch.testing.assert_close(stats.flush(), torch.tensor([[0, 0, 0], [0, 24, 24]]))
        stats.current[1, 0] = 1
        stats.finish_forward()
        with self.assertRaisesRegex(RuntimeError, "Missing kernel alignment"):
            stats.flush()

    def test_independently_aligned_triton_chunks(self):
        raw = torch.tensor([[2, 2, 0]])
        stats = PaddingWorkAccumulator(raw, None, replicated_routes=True)
        stats.current.copy_(raw)
        stats.add_chunk(0, torch.tensor([[0, 1], [-1, -1]]), 8)
        stats.add_chunk(0, torch.tensor([[0, 1]]), 4)
        torch.testing.assert_close(stats.current, raw)
        stats.finish_forward()
        torch.testing.assert_close(stats.flush(), torch.tensor([[12, 12, 0]]))

    def test_small_replicated_forward_discards_chunk_work_and_raw_counts(self):
        template = torch.zeros((1, 2), dtype=torch.long)
        stats = PaddingWorkAccumulator(template, None, replicated_routes=True, min_tokens=3)
        stats.current.fill_(2)
        stats.add_chunk(0, torch.tensor([0, 1]), 8)
        stats.finish_forward(valid_tokens=2)
        stats.current[0, 1] = 3
        stats.set_block_size(0, 4)
        stats.finish_forward(valid_tokens=3)
        raw, padded = stats.flush_counts()
        torch.testing.assert_close(raw, torch.tensor([[0, 3]]))
        torch.testing.assert_close(padded, torch.tensor([[0, 4]]))

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_reconciles_sharded_and_replicated_routes_before_rounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "rendezvous").as_uri()
            torch.multiprocessing.spawn(check_padding_on_two_ranks, args=(rendezvous,), nprocs=2)
