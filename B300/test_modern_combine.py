import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import modern_combine, run, v3_combine
else:
    import modern_combine, run, v3_combine


class CombineTest(unittest.TestCase):
    def test_first_flip(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            for stage in ("original", "repeat", "online", "direct"):
                rows = list(range(64))
                if stage in ("online", "direct"):
                    rows[4] = rows[10] = 100
                run.write(d / f"{stage}-probes.json", rows)
            self.assertEqual(modern_combine.select(d), 4)
            rows[20] = -1
            run.write(d / "direct-probes.json", rows)
            with self.assertRaises(ValueError):
                modern_combine.select(d)

    def test_reconstruct(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        ids = torch.arange(8).repeat(1024, 1)[:, :6]
        weights = torch.ones_like(ids, dtype=torch.float32)
        def load(kind, rank):
            if kind == "route":
                return ids, weights
            mask = ids == rank
            rows = mask.any(dim=1)
            active = torch.full((int(rows.sum()), 2), rank, dtype=torch.bfloat16)
            return (torch.where(mask, 0, -1)[rows], weights[rows], active, active,
                    torch.full((1024, 2), 15, dtype=torch.bfloat16))
        values = v3_combine.reconstruct(load, 6, 1, 2)
        self.assertEqual(values[-1], dict(local_mismatch=0, combine_mismatch=0, elements=2048))
        self.assertTrue(torch.equal(values[2], values[4]))
        self.assertTrue(torch.equal(values[0][1, :, 0].float(), torch.arange(6).float()))
