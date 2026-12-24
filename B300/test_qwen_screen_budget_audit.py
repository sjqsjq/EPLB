"""CPU fixtures exercise real planner code patched exactly as in the 083 overlay."""
import csv
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_near_threshold
import qwen_screen_budget_audit as audit


class BudgetAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        source = cls.root/'OEPLB/src'
        source.mkdir(parents=True)
        for name in ('config.py','controller.py','paper_planner.py','rebalancer.py'):
            shutil.copyfile(HERE.parent/'OEPLB/src'/name, source/name)
        overlay = cls.root/'local083-tolerance-runtime'
        package = overlay/'python/sglang'
        impl = package/'srt/managers/pb_oeplb'
        impl.mkdir(parents=True)
        patch_near_threshold.patch(cls.root, package)
        shutil.copyfile(source/'rebalancer.py', impl/'rebalancer.py')
        manifest = {str(p.relative_to(package)):audit.sha(p.read_bytes()) for p in impl.glob('*.py')}
        (overlay/'local083-source.json').write_text(json.dumps(manifest))
        cls.planner,_ = audit.load_planner(cls.root)

    def test_first_divergence_counts_unsuccessful_steps(self):
        # The tied maxima in layer 0 cause the first search to fail. Only
        # tolerance zero admits layer 1, which has one removable block.
        loads = np.array([[2]*4+[0]*12, [1,1,0,0]+[1,0]*6])
        initial = np.tile(np.arange(16),(2,1))
        blocks = np.ones(2,dtype=int)
        results,pairs = audit.measure(self.planner,(1,loads,blocks,1),initial,{},audit.TOLS,True)
        self.assertEqual(results[0][0]['peak_blocks_saved'],1)
        self.assertEqual(results[0][0]['failed_steps'],1)
        self.assertEqual(pairs[0]['first_different_step'],2)
        self.assertEqual(pairs[0]['first_different_swap'],1)
        self.assertIsNone(pairs[2]['first_different_step'])
        self.assertEqual(pairs[2]['distinct_final_map'],0)
        self.assertEqual(pairs[2]['peak_blocks_forgone'],0)
        for tol,(row,actual,_) in results.items():
            plain = self.planner.build_swap_plan(loads, initial, 8, blocks, row['budget'], tol)
            self.assertEqual(actual.swaps,plain.swaps)
            self.assertTrue(np.array_equal(actual.placement,plain.placement))
            self.assertLess(actual.steps,row['termination_bound'])

    def test_mixed_blocks_reduction(self):
        rows = np.array([[1,1,0,0]+[1,0]*6,[2,2,0,0]+[1,1]*6])
        blocks = np.array([64,128])
        mapping = np.tile(np.arange(16),(2,1))
        results,_ = audit.measure(self.planner,(10,rows*blocks[:,None],blocks,1),mapping,{},audit.TOLS)
        self.assertEqual(results[0][0]['peak_rows_saved'],320)
        self.assertEqual(results[0][0]['peak_blocks_saved'],3)
        self.assertEqual(results[1][0]['peak_blocks_saved'],2)
        self.assertEqual(results[2][0]['peak_blocks_saved'],0)
        self.assertEqual(audit.termination_bound(rows*blocks[:,None],blocks),6)

    def test_history_does_not_look_ahead(self):
        rng = np.random.default_rng(234)
        windows = [(i,rng.integers(1,15,(4,16)),np.ones(4,dtype=int),4)
                   for i in range(1,13)]
        start = np.tile(np.arange(16),(4,1))

        def replay(seq):
            original = {}
            for w in seq:
                for t in audit.TOLS:
                    p = self.planner.build_swap_plan(w[1],start,8,w[2],300,t)
                    original['frozen',w[0],t] = dict(steps=str(p.steps), checks=str(p.checks),
                        pairs=str(len(p.swaps)),stop_reason=p.stop_reason,
                        plan_sha=audit.sha(repr(p.swaps).encode()),map_sha=audit.sha(p.placement.tobytes()))
            return audit.replay(self.planner,{'frozen':start},seq,original)

        plans,pairs = replay(windows)
        self.assertEqual(len(plans), 12*6+8+4*3)
        self.assertEqual(len(pairs), 12*6+4*3)
        current = audit.sha(start.tobytes())
        for i in range(1,13):
            rows = [r for r in plans if r['stage'].startswith('warm_') and r['ordinal']==i]
            self.assertEqual({r['tolerance'] for r in rows}, {1} if i<=8 else {0,1,2})
            self.assertEqual({r['start_sha'] for r in rows},{current})
            current = next(r['map_sha'] for r in rows if r['tolerance']==1)
        _,prior,blocks,n = windows[-1]
        changed,_ = replay(windows[:-1]+[(12,prior[:,::-1],blocks,n)])
        self.assertEqual([r for r in plans if r['window']<12],[r for r in changed if r['window']<12])

    def test_end_to_end_equal_windows_and_bad_reference(self):
        folder = self.root/audit.CAPTURE
        (folder/'windows').mkdir(parents=True)
        (folder/'status.json').write_text(json.dumps(dict(action='done',windows=12)))
        (folder/'audit.json').write_text(json.dumps(dict(active=True,commits=0)))
        start = np.tile(np.arange(128),(94,1))
        for path in audit.MAP_FILES.values():
            dest = self.root/path
            dest.parent.mkdir(exist_ok=True)
            dest.write_text(json.dumps(dict(physical_to_logical_map=start.tolist())))
        for i in range(1,13):
            np.savez(folder/'windows'/f'{i}.npz',padded=np.full_like(start,128),
                     mapping=start,blocks=128,samples=1)
        original = [dict(mapping=name,window=i,tolerance=t,steps=0,checks=0,pairs=0,
                         stop_reason='threshold',plan_sha=audit.sha(b'[]'),map_sha=audit.sha(start.tobytes()))
                    for name in audit.MAP_FILES for i in range(1,13) for t in audit.TOLS]
        audit.write(self.root/'screen.csv',original)
        out = self.root/'out'
        audit.audit(self.root,out,self.root/'screen.csv')
        with (out/'divergence.csv').open() as fp:
            pairs = list(csv.DictReader(fp))
        self.assertEqual(len(pairs),252)
        self.assertTrue(all(r['first_different_step']=='' and r['distinct_final_map']=='0' for r in pairs))
        self.assertEqual(audit.read(out/'summary.json')['ordered_windows'],list(range(1,13)))
        original[0]['plan_sha']='invalid'
        audit.write(self.root/'bad.csv',original)
        with self.assertRaisesRegex(ValueError,'Original screen mismatch'):
            audit.audit(self.root,self.root/'bad',self.root/'bad.csv')
        self.assertFalse((self.root/'bad').exists())


if __name__=='__main__':
    unittest.main()
