"""CPU recorder conversion fixtures, with no real measurement data."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

if __package__:
    from .convert_native_routes import convert
else:
    from convert_native_routes import convert


class NativeRouteConversionTests(unittest.TestCase):
    def test_v3_reduces_unique_dp_ranks_and_excludes_nonprefill(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dumps = []
            placement = torch.arange(256).repeat(61, 1)
            for rank in range(8):
                counts = torch.zeros((61, 256), dtype=torch.int32)
                counts[3:, rank*8:(rank+1)*8] = 1
                row = dict(rank=rank, forward_pass_id=1, gatherer_key="primary",
                           capture_mode="EXTEND", capture_tokens=1, capture_extend_tokens=1,
                           global_physical_count=counts)
                path = root / f"{rank}.pt"
                torch.save(dict(last_physical_to_logical_map=placement,
                                records=[row, dict(row, forward_pass_id=2, capture_mode="DECODE")]), path)
                dumps.append(path)
            output = root / "routes.jsonl"
            stats = convert(dumps, output, "v3", "fixture", "model", "runtime", [])
            self.assertEqual(stats, {"forwards": 1, "omitted_forwards": 1, "tokens": 8})
            meta, record = map(json.loads, output.read_text().splitlines())
            self.assertEqual(meta["physical_to_logical"], "identity")
            self.assertEqual(record["tokens"], 8)
            self.assertEqual(len(record["counts"]), 58)
            self.assertEqual(record["counts"][0][:64], [1] * 64)


if __name__ == "__main__":
    unittest.main()
