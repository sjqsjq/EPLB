import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local095_arm as d
from test_client import frame, sse, END


class ClientPrefixes(unittest.IsolatedAsyncioTestCase):
    async def test_optional_and_exact(self):
        ids = list(range(32))
        async def read(flag):
            data = sse(frame([0], 1), frame(ids[1:], 32, 'length'), END)
            with patch.dict(os.environ, AERO_PRIVATE_PREFIX_DIGESTS=flag):
                return await d.client.read_stream(data, 128, 32, 0, iter([1., 2.]).__next__)
        original, extended = await read('0'), await read('1')
        prefixes = extended.pop('output_prefix_sha256')
        self.assertEqual(original, extended)
        self.assertEqual(prefixes, {str(k):d.client.digest(ids[:k]) for k in (1,8,16)})


class NativeArms(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def test_nested(self):
        def record(name, final, first):
            dest = self.work/name
            dest.mkdir()
            prefix = {'1':'1'*64, '8':'2'*64, '16':'3'*64}
            (dest/'requests.jsonl').write_text('\n'.join(
                json.dumps(dict(output_prefix_sha256=p)) for p in (prefix,dict(prefix, **{'1':first*64,'16':final*64}))))
            return dest, dict(requests=2, workload_sha256='w'), ['4'*64, final*64], []
        a = record('A','3','1')
        b = record('B','9','1')
        self.assertEqual([r['matching'] for r in d.prefix_agreement(a,b)][:4], [2,2,1,1])
        with self.assertRaises(ValueError):
            d.prefix_agreement(a, record('C','3','2'))

    def test_deadline_stop_and_disk(self):
        with patch.object(d.time,'time',return_value=d.END-4000), patch.object(
                d.shutil,'disk_usage',return_value=SimpleNamespace(free=4*1024**3)):
            d.guard(self.work, d.END)
            for invalid in (d.END + 1, d.END - 3900):
                with self.assertRaises(ValueError):
                    d.guard(self.work, invalid)
            (self.work/'STOP').touch()
            with self.assertRaises(RuntimeError):
                d.guard(self.work, d.END)

    def test_frozen_controls_and_independent_start(self):
        baseline = d.reference()
        stream = self.work/d.job_for('identity').stream
        stream.write_text('fixture')
        stream.with_suffix('.metadata.json').write_text('{}')
        original = d.run.command
        def validate(args, root, trial, manifest):
            kind, argv, env = d.run.command(trial, args.model, 31080)
            self.assertEqual(kind, 'identity')
            self.assertNotIn('--enable-aero', argv)
            self.assertNotIn('--enable-eplb', argv)
            self.assertEqual(argv[-2:],['--max-total-tokens','990336'])
            self.assertEqual((trial.count,trial.ep,trial.concurrency,trial.input_len,trial.output_len),
                             (8192,8,128,1024,32))
            self.assertEqual(env['AERO_EXPERIMENT_VARIANT'], '')
            self.assertEqual(manifest['workload_sha256'], baseline['workload_sha256'])
            self.assertEqual(d.run.sha(root/'inputs'/trial.stream), d.run.sha(stream))
        a = SimpleNamespace(private=self.work,work=self.work,until="unused")
        setup = (dict(source_sha256={'src':'v'}), self.work/'sglang', dict(config={},code_sha='a'), self.work/'model')
        with patch.object(d,'setup',return_value=setup), patch.object(d,'guard'), \
                patch.object(d.run,'deadline',return_value=d.END), patch.object(d.run,'run_one',side_effect=validate), \
                patch.object(d,'check_input',return_value=(stream, baseline)), patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''):
            for arm in d.NATIVE:
                a.arm = arm
                d.execute(a)
                self.assertIs(d.run.command,original)
                with self.assertRaises(FileExistsError):
                    d.execute(a)


if __name__ == '__main__':
    unittest.main()
