"""CPU fixtures for LOCAL-095. All fields and hashes below are synthetic."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local095_pairs as pairs
from workload import digest
from run import Trial


class Local095Pairs(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.work = self.base / 'new'
        self.private = [self.base / 'first', self.base / 'second']
        self.out = self.base / 'out'
        self.inputs = [[i, i//4, 'prover' if i < 4 else 'book', digest([i]), 32] for i in range(8)]
        config = patch.multiple(pairs, COUNT=8, WORKLOAD=digest(self.inputs))
        config.start()
        self.addCleanup(config.stop)
        self.dirs = {}
        for j, mode in enumerate((*pairs.NATIVE, *pairs.WINDOWS)):
            self.add(mode, j)

    def add(self, mode, j):
        native = mode in pairs.NATIVE
        fixed = mode.startswith('fixed')
        job = Trial('main', 8, 8, 1024, 32, 128, 1, 'prover_book',
                    mode if native or fixed else 'aero')
        arm = (self.work / f'q235-local095-{mode}-01' if native else
               pairs.control_path(self.private[j % 2], 'prover_book', mode, 32))
        folder = arm / 'runs' / job.key
        folder.mkdir(parents=True)
        self.dirs[mode] = folder
        config = dict(index=dict(revision=pairs.REVISION, index_sha256=pairs.INDEX),
                      model='REDACT_PRIVATE_PATH', staging_mib=4096)
        manifest = dict(code_sha=str(j)*40, runtime_code_sha='a'*40,
                        strict_source_sha256={'foo': 'b'*64}, config=config)
        (arm/'manifest.json').write_text(json.dumps(manifest))
        log = folder/'server.log'
        lines = []
        if native:
            lines += ["server_args=ServerArgs(enable_eplb=False, enable_pb_oeplb=False, "
                      "ep_num_redundant_experts=0, init_expert_location='trivial')",
                      "The server is fired up and ready to roll!"]
        for rank in range(8):
            info = [f'KV Cache is allocated. #tokens: {pairs.KV}']
            if not native:
                state = 'FIXED' if fixed else 'TRACK'
                info.extend([f'[AERO] TRACK: window={pairs.WINDOWS[mode]} recovery=8 budget=300 min_swaps=8',
                             'planner work metric: fixed (mode=padded, alignment=128)',
                             '[AERO] qwen audit passed',
                             f'[AERO] window=1 samples=5 state={state} change=None headroom=0.1 '
                             'steps=8 checks=8 swaps=8 worst_ratio=1.45',
                             '[PB-OEPLB] window#1: issued 8 swap(s)',
                             '[PB-OEPLB] 8 swap(s) done (2.0ms) | total=8 | stage+commit host time'])
                if fixed:
                    info.append(f'[B300] variant={mode}')
            lines += [f'[time EP{rank}] {s}' for s in info]
        log.write_text('\n'.join(lines)+'\n')
        done = dict(vars(job), code_sha=manifest['code_sha'], model_revision=pairs.REVISION,
                    index_sha256=pairs.INDEX, model_backend='deepep-fp8', elapsed_s=12,
                    staging_mib=4096, audit=pairs.engine.audit(log,'identity' if native else 'aero'))
        (folder/'done.json').write_text(json.dumps(done))
        rows = []
        for i, phase, domain, inp, length in self.inputs:
            token = (0 if mode=='identity' else int(i % 4 > 0) if mode=='repeat' else (0,0,1,2)[i % 4])
            rows.append(dict(index=i, phase=phase, domain=domain, input_sha256=inp, input_tokens=1024,
                             output_sha256=digest([token]*length), output_tokens=length,
                             first_chunk_tokens=1, start_s=i, end_s=i+.4, ttft_ms=1+i, tpot_ms=1.,
                             extra='REDACT_REQUEST', output_prefix_sha256={'1':digest([token])}))
        (folder/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        cfg = dict(count=8, scenario=job.scenario, concurrency=128, probes=0, unique_inputs=8,
                   input_len=1024, output_len=32, workload_sha256=pairs.WORKLOAD)
        (folder/'summary.json').write_text(json.dumps(pairs.client.summarize(cfg,rows,dict(duration_s=8))))

    def report(self):
        return pairs.report(self.private, self.work, self.out)

    def test_split_archives_strata_metrics_redaction_and_no_overwrite(self):
        self.assertEqual(self.report(), (24,84))
        with (self.out/'summary.csv').open() as f:
            rows = {(r['arm'],r['scope']):r for r in csv.DictReader(f)}
        self.assertEqual(rows['repeat','full']['exact_first'],'2')
        row = rows['aero','book']
        for key in ('native_agree','agreeing_native_match','disagreement_match_first',
                    'disagreement_match_repeat','disagreement_match_neither','different_from_both'):
            self.assertEqual(row[key], '1')
        with (self.out/'pairs.csv').open() as f:
            results = list(csv.DictReader(f))
        pair, = [r for r in results if (r['method'],r['baseline'],r['scope'])==('adaptive64','fixed64','full')]
        self.assertEqual(pair['matching_requests'],'8')
        self.assertEqual(float(pair['throughput_gain_pct']),0.)
        for doc in self.out.iterdir():
            for secret in ('REDACT', digest([0]), digest([1]*32), str(self.base)):
                self.assertNotIn(secret, doc.read_text())
        with self.assertRaises(FileExistsError):
            self.report()

    def test_undefined_native_subset(self):
        cells = pairs.agreement(['a'],['b'],['c'])
        self.assertIsNone(cells['agreeing_native_match_pct'])
        self.assertEqual(cells['different_from_both'],1)

    def test_corrupt_records(self):
        path = self.dirs['repeat']/'requests.jsonl'
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        for key, value in [('input_sha256','1'*64),('output_sha256','2'*64),('start_s',2.9),
                           ('ttft_ms',1111),('phase',0)]:
            changed = rows.copy()
            changed[4] = dict(rows[4], **{key:value})
            path.write_text(''.join(json.dumps(r)+'\n' for r in changed))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.report()
            self.assertFalse(self.out.exists())

    def test_mislabelled_or_mismatched_runtime(self):
        src = self.dirs['adaptive32']
        for path, old, new in [(src/'server.log','window=32 recovery','window=16 recovery'),
                               (src/'server.log','budget=300','budget=150'),
                               (src/'server.log','#tokens: 990336','#tokens: 900000'),
                               (src/'done.json',pairs.REVISION,'1'*40),
                               (src.parents[1]/'manifest.json','a'*40,'e'*40)]:
            text = path.read_text()
            self.assertIn(old,text)
            path.write_text(text.replace(old,new,1))
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.report()
            self.assertFalse(self.out.exists())
            path.write_text(text)

    def test_missing_or_ambiguous_archive(self):
        with self.assertRaises(ValueError):
            pairs.locate('fixed16', [], self.work)
        alt = self.base/'other'
        self.private.append(alt)
        copy = pairs.control_path(alt,'prover_book','fixed16',32)/'runs'/'x'
        copy.mkdir(parents=True)
        (copy/'done.json').write_text('{}')
        with self.assertRaises(ValueError):
            self.report()


if __name__ == '__main__':
    unittest.main()
