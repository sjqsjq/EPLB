import tempfile
from pathlib import Path
import unittest

import numpy as np

if __package__:
    from . import qwen_window_compare as w, qwen_static as q
else:
    import qwen_window_compare as w, qwen_static as q


class SupplementTest(unittest.TestCase):
    def test_greedy(self):
        profile = np.arange(1,129,dtype=int)[None,:].repeat(94,0)
        maps,_ = q.construct(profile,"datafore")
        self.assertTrue(all(sorted(x)==list(range(128)) for x in maps))
        self.assertEqual(len(set(profile[0,maps[0]].reshape(8,16).sum(1))),1)
        with self.assertRaises(ValueError):
            q.construct(profile[:1],"datafore")

    def test_cluster(self):
        try:
            import scipy.optimize
        except ImportError:
            self.skipTest("SciPy not available")
        groups,stats = q.cluster(np.ones(128,dtype=int))
        self.assertEqual([len(g) for g in groups],[16]*8)
        self.assertEqual(sorted(sum(groups,[])),list(range(128)))
        self.assertEqual(stats["gap"],0)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"0001.npz"
            raw = np.repeat((np.arange(128)+1)[None,:],94,axis=0)
            mapping = np.repeat(np.arange(127,-1,-1)[None,:],94,axis=0)
            padded = (raw+127)//128*128
            np.savez(path,raw=raw,mapping=mapping,padded=padded,blocks=128,samples=1,
                     planned=mapping,steps=0,checks=0)
            rows,profile = w.replay(path)
            self.assertEqual(len(rows),3)
            self.assertTrue(np.array_equal(profile,raw[:,::-1]))
            self.assertEqual(rows[0]["checks"],0)

    def test_gap(self):
        rows, loads = [12,4,8,0], [16,8]
        self.assertIsNone(w.max_delta(rows,loads,1)[0])
        self.assertEqual(w.planner._first_improvement(rows,loads,1)[0][:2],(1,3))

    def test_static_evidence(self):
        if __package__:
            from . import engine
        else:
            import engine
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"check.log"
            lines = [f"[2026 EP{i}] [B300] static map verified rank={i} sha={'b'*64}\n" for i in range(8)]
            for count in (7,8):
                path.write_text("The server is fired up and ready to roll!\n"+"".join(lines[:count]))
                self.assertEqual(engine.audit(path,"static")["active"],count==8)
