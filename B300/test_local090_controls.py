"""CPU-only tests of short controls, rank evidence, and the drain boundary."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_local090_controls as c
import local090_budget as budget


class ShortControls(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _logs(self, mode):
        lines = []
        fixed = mode in c.FIXED
        for rank in range(8):
            statements = [
                f'KV Cache is allocated. #tokens: {c.KV}',
                'qwen audit passed',
                f'[AERO] TRACK: window={mode[5:] if fixed else 16} recovery=8 budget=300 min_swaps=8',
                (f'[B300] variant={mode}' if fixed else
                 f'[AERO-PLANNER-CONTROL] metric={mode} collection=padded threshold_block={1 if mode=="raw" else 128}'),
                '[PB-OEPLB] window#1: issued 9 swap(s)',
                '[PB-OEPLB] 9 swap(s) done (1.2ms) | total=9 | stage+commit host time',
            ]
            lines.extend(f'[time EP{rank}] {s}' for s in statements)
        log = self.root/'server.log'
        log.write_text('\n'.join(lines))
        row = dict(method=mode if fixed else 'aero',windows=2,FIXED=2 if fixed else 0,
                   commits=1,committed_pairs=9,alignment=128)
        return row,log

    def test_policy_and_rank_evidence(self):
        for mode in c.FIXED+c.METRICS:
            row,log = self._logs(mode)
            c.verify(self.root,row,mode)
            log.write_text(log.read_text().replace('EP7] KV Cache', 'EP7] wrong KV'))
            with self.assertRaises(ValueError):
                c.verify(self.root,row,mode)

    def test_mislabeled_variant(self):
        for actual,claimed in [('fixed32','fixed64'),('padded','raw')]:
            row,_ = self._logs(actual)
            with self.assertRaises(ValueError):
                c.verify(self.root,row,claimed)

    def test_reference_and_workload(self):
        job = c.job_for('prover_book','fixed64')
        self.assertEqual((job.stream,job.method,job.concurrency),('prover_book-8192-1024-32.jsonl','fixed64',128))
        self.assertEqual(c.job_for('book','raw').method, 'aero')
        a = SimpleNamespace(mode='fixed32',domain='prover_book',private=self.root,work=self.root/'work')
        self.assertEqual(c.reference(a).name, 'q235-local084-prover_book-aero-32')
        a.mode = 'raw'
        self.assertEqual(c.reference(a),a.work/'q235-local090-prover_book-padded-32')
        a.mode = 'padded'
        self.assertIsNone(c.reference(a))

    def test_ordered_phase_durations(self):
        row = dict(scenario='prover_book',requests=4,duration_s=8)
        reqs = [dict(index=i,phase=i//2,domain='prover' if i<2 else 'book',input_tokens=1024,output_tokens=32,
                     start_s=i*2,end_s=i*2+1,ttft_ms=i+1,tpot_ms=2) for i in range(4)]
        path = self.root/'requests.jsonl'
        path.write_text('\n'.join(map(json.dumps,reqs)))
        parts,_ = c.phases(self.root,row,'fixed32')
        self.assertEqual([p['duration_s'] for p in parts],[3,3])
        reqs[2]['start_s'] = 2.99
        path.write_text('\n'.join(map(json.dumps,reqs)))
        with self.assertRaises(ValueError):
            c.phases(self.root,row,'fixed32')


    def test_two_volume_fixed_launch_and_budget(self):
        work = self.root/'work'
        work.mkdir()
        private = self.root/'history'
        base = private/'q235-local084-controls-inputs'
        base.mkdir(parents=True)
        a = SimpleNamespace(mode='fixed32',domain='prover_book',private=private,work=work,
                            until='2026-12-24T03:08:21Z',metric_preflight=None)
        source = base/c.job_for(a.domain,a.mode).stream
        source.write_text('{}')
        source.with_suffix('.sha256').write_text(c.run.sha(source))
        source.with_suffix('.metadata.json').write_text('{}')
        original = c.run.command
        def launch(args,root,job,manifest):
            self.assertEqual(args.archive_reserve_seconds,900)
            self.assertEqual(manifest['end'],budget.HARD_END)
            self.assertEqual((root/'inputs'/job.stream).resolve(),source.resolve())
            self.assertEqual(job.method,'fixed32')
            self.assertEqual(os.environ['AERO_RAW_PLANNER'],'0')
        with (patch.dict(os.environ), patch.object(c.run,'deadline',return_value=budget.HARD_END),
              patch.object(budget,'guard') as guard,patch.object(c,'check_reference'),
              patch.object(c,'runtime',return_value=(work,work,{'config':{'staging_mib':4096}})),
              patch.object(c.client,'prepare',return_value=([],dict(workload_sha256='test'))),
              patch.object(c.run,'event'),patch.object(c.run,'run_one',side_effect=launch) as service):
            c.execute(a)
            service.assert_called_once()
            guard.assert_called_with(work,budget.HARD_END,780)
            with self.assertRaises(FileExistsError):
                c.execute(a)
            service.assert_called_once()
        self.assertIs(c.run.command,original)
        self.assertEqual([p.name for p in private.iterdir()],[base.name])

    def test_no_false_raw(self):
        a = SimpleNamespace(mode='raw',metric_preflight=None,private=self.root)
        with patch.object(c,'setup',return_value=({'source_sha256':{}},self.root,{},self.root)):
            with self.assertRaisesRegex(ValueError,'No verified raw/padded'):
                c.runtime(a)


if __name__=='__main__':
    unittest.main()
