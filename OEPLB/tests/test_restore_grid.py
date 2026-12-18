"""Exercise grid restoration on small, isolated fixtures without model weights."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from OEPLB.scripts import restore_grid as grid


class GridTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        config = patch.multiple(grid, ROOT=self.root, HASHES={})
        config.start()
        self.addCleanup(config.stop)

    def fixture(self, source, destination, expected_id, length, ignore_eos):
        src, dst = self.root / source, self.root / destination
        src.parent.mkdir(exist_ok=True)
        row = dict(id="sample", prompt="∑ 中文", max_tokens=1, temperature=0, ignore_eos=False)
        src.write_text(json.dumps(row) + "\n", encoding="utf-8")
        row.update(id=expected_id, max_tokens=length, ignore_eos=ignore_eos)
        data = (json.dumps(row, ensure_ascii=source.startswith("bookcorpus")) + "\n").encode()
        grid.HASHES[destination] = hashlib.sha256(data).hexdigest()
        return dst, data

    def test_special_512_request_source_and_fixed_output(self):
        dst, expected = self.fixture("comprehensive_grid/L4096_O256.jsonl",
                                     "comprehensive_grid/L4096_O1024.jsonl",
                                     "L4096_O1024_0", 1024, True)
        grid.ensure_grid(dst)
        self.assertEqual(grid.restore(dst).read_bytes(), expected)

    def test_bookcorpus_and_existing_file(self):
        dst, expected = self.fixture("bookcorpus_grid/long_short.jsonl",
                                     "bookcorpus_grid/long_medium.jsonl",
                                     "longin_mediumout_0", 256, False)
        self.assertEqual(grid.restore(dst).read_bytes(), expected)
        dst.write_bytes(b"local")
        grid.ensure_grid(dst)
        with self.assertRaisesRegex(ValueError, "Left untouched"):
            grid.restore(dst)
        self.assertEqual(dst.read_bytes(), b"local")

    def test_mismatch_leaves_no_file_and_unknown_target_is_ignored(self):
        dst, _ = self.fixture("final_grid/L256_O1.jsonl", "final_grid/L256_O64.jsonl",
                              "L256_O64_0", 64, True)
        grid.HASHES["final_grid/L256_O64.jsonl"] = "bad"
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            grid.ensure_grid(dst)
        self.assertFalse(dst.exists())
        self.assertFalse(list(dst.parent.glob(".grid-*")))
        unknown = dst.with_name("custom.jsonl")
        grid.ensure_grid(unknown)
        self.assertFalse(unknown.exists())
