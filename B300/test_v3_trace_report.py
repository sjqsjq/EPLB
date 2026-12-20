import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import v3_trace_report as trace
else:
    import v3_trace_report as trace


class TestTrace(unittest.TestCase):
    def make_traces(self, folder, missing=False, duplicate=False):
        for rank in range(8):
            shape = [0 if rank else 1024, 7168]
            rows = [dict(layer=i, rank=rank, shape=shape, combined_shape=shape,
                         partial_shape=[1024, 7168], inputs="a", routes="b", weights="c",
                         partial="d", combined="e",
                         experts={0 if duplicate else rank: [1023 if missing else 1024, "f"]})
                    for i in trace.LAYERS]
            (folder / f"original-512.{rank}.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows))

    def test_first_difference(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_traces(Path(d))
            a = trace.load_layers(Path(d), "original")
            b = trace.load_layers(Path(d), "original")
            b[4]["combined"][0] = "g"
            b[5]["inputs"][0] = "h"
            diff = trace.compare(a, b)
            self.assertEqual(diff["combined"], {"first": 4, "count": 1})
            self.assertEqual(diff["inputs"]["first"], 5)
            self.assertIsNone(diff["experts"]["first"])

    def test_incomplete_or_duplicated_outputs_fail(self):
        with tempfile.TemporaryDirectory() as d:
            for missing in [True, False]:
                self.make_traces(Path(d), missing=missing, duplicate=not missing)
                with self.assertRaises(ValueError):
                    trace.load_layers(Path(d), "original")
