"""CPU-only checks for the new optional, early-gated exchange comparison."""
import fcntl
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_freeze_book_diagnostic as d


class Matched(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.original = self.root/'private'
        self.original.mkdir()
        work = self.root/'new'
        work.mkdir()
        self.a = SimpleNamespace(root=self.root, renewed_work=work, early=True, confirmed=True,
                                 kv_target=990272, mode='freeze')

    def test_actual_capacity(self):
        log = self.root/'startup.log'
        good = [f'[DP{i} EP{i}] KV Cache is allocated. #tokens: 990272, K size: 1.0 GB, V size: 1.0 GB' for i in range(8)]
        log.write_text('\n'.join(good))
        self.assertEqual(d.verify_startup(log,990272), [990272]*8)
        for lines in (good[:-1],good+good[:1],good[:-1]+[good[-1].replace('990272','990336')],
                      good[:-1]+[good[-1].replace('EP7','EP8')]):
            log.write_text('\n'.join(lines))
            with self.assertRaises(ValueError):
                d.verify_startup(log,990272)

    def test_reserve_and_busy(self):
        def admit(delta, owners=''):
            with patch.object(d.time,'time',return_value=d.RENEWED_END-delta), patch.object(
                d.shutil,'disk_usage',return_value=SimpleNamespace(free=3*1024**3)), patch.object(
                d.subprocess,'check_output',side_effect=['0\n1\n2\n3\n4\n5\n6\n7\n',owners]):
                return d.admission(self.a,self.original,d.RENEWED_END)
        self.assertEqual(admit(4000),self.a.renewed_work.resolve())
        with self.assertRaises(ValueError):
            admit(2819)
        with self.assertRaises(RuntimeError):
            admit(4000,'423')
        self.a.early = False
        with self.assertRaises(ValueError):
            admit(4000)

    def test_lock_contention(self):
        for file in ('route-baselines-next.lock','.campaign.lock'):
            (self.original/file).touch()
        for file in ('route-baselines-next.lock','.campaign.lock'):
            with (self.original/file).open('rb') as fp, patch.object(d,'measure') as measure:
                fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    d.main(self.a)
                measure.assert_not_called()
        with patch.object(d,'measure') as measure:
            d.main(self.a)
            measure.assert_called_once_with(self.a)

    def test_clock_and_completion_order(self):
        events = [(0,1)]*4096 + [(45.,45.+k/1000) for k in range(4096,0,-1)]
        points = d.book_progress(events)
        self.assertEqual(len(points),32)
        self.assertEqual(points[3]['completed'],512)
        self.assertAlmostEqual(points[3]['elapsed_s'],.512)
        self.assertAlmostEqual(points[-1]['seconds_since_512'],3.584)
        self.assertAlmostEqual(points[-1]['throughput'],1000.)


if __name__ == '__main__':
    unittest.main()
