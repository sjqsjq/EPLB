"""CPU-only tests of copy isolation, schedule behavior and strict/log gates."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import local095_diagnostics as diag
else:
    import local095_diagnostics as diag


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def load(path):
    spec = importlib.util.spec_from_file_location('test_local095_scheduler', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PaperScheduler


class Controls(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name).resolve()
        self.old = work / 'archive'
        self.root = work / 'controls'
        self.base = work / 'production/python/sglang'
        for name in ('sgl_kernel', 'sglang-0.5.6.post2.dist-info'):
            directory = self.base.parent / name
            directory.mkdir(parents=True)
            (directory / 'fixture').write_text('cpu-only')
        for rel, hooks in diag.preflight.HOOKS.items():
            path = self.base / 'srt' / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('\n'.join(hooks))
        shutil.copytree(diag.HERE.parent / 'OEPLB/src', self.base / diag.MANAGER)
        self.before = diag._source_hashes(self.base)
        self.base_record = dict(source_sha256=self.before, active_sglang=str(self.base),
                                status='passed', strict=True, model={'model_id': 'q235'},
                                versions={'sglang': diag.preflight.VERSION}, dispatch_alignment=128,
                                compute_capabilities=[[10, 3]] * 8, grouped_fp8_geometry={'K': 4096},
                                grouped_fp8_probe='ok', native_rmsnorm_probe='ok')
        write(self.old / 'q235.route-production.strict.json', self.base_record)
        write(self.old / 'q235-prover-book-256-fixed16/manifest.json',
              dict(config=dict(model=str(work / 'mock-model'))))

    def mock_evidence(self, arm):
        """Simulate only the strict JSON format; never invoke CUDA from a CPU test."""
        folder = self.root / arm
        pkg = folder / 'python/sglang'
        write(folder / 'strict.json', dict(self.base_record, active_sglang=str(pkg),
                                           source_sha256=diag._source_hashes(pkg)))
        return pkg

    def test_independent_sources_and_one_variable(self):
        diag.prepare(self.old, self.root)
        original = load(self.base / diag.SCHED)(8, 64, 8)
        first = self.root / diag.ARMS[0] / 'python/sglang'
        second = self.root / diag.ARMS[1] / 'python/sglang'
        for rel in (diag.SCHED, diag.MANAGER + 'controller.py', '../sgl_kernel/fixture'):
            self.assertEqual(len({os.stat(p / rel).st_ino for p in (self.base, first, second)}), 3)
        policies = [original]
        for arm in diag.ARMS:
            pkg = self.mock_evidence(arm)
            strict, path = diag.verified_runtime(self.root, arm)
            self.assertEqual(path, pkg)
            self.assertEqual({k for k in self.before if self.before[k] != strict['source_sha256'][k]},
                             {diag.SCHED})
            with self.assertLogs('sglang.srt.managers.pb_oeplb.controller', level='INFO') as logs:
                policy = load(pkg / diag.SCHED)(8, 64, 8)
            self.assertIn('arm=' + arm, logs.output[0])
            self.assertIn(diag.sha(pkg / diag.SCHED), logs.output[0])
            self.assertEqual(policy.state, 'TRACK')
            policies.append(policy)
        # Identical recorded evidence yields exactly the same state and planning gates.
        # Only sampling in QUIET or the length in RECOVER can differ.
        states = []
        for counts, headroom in [([[20, 0]], 0)] * 4 + [([[0, 20]], .1)] + [([[0, 20]], 0)] * 2:
            decisions = [s.evaluate(counts, headroom, 3) for s in policies]
            self.assertEqual([vars(d) for d in decisions], [vars(decisions[0])] * 3)
            state = decisions[0].state
            states.append(state)
            self.assertEqual([s.sample_interval for s in policies],
                             [4, 1, 4] if state == 'QUIET' else [1, 1, 1])
            self.assertEqual([s.window_size for s in policies],
                             [8, 8, 64] if state == 'RECOVER' else [64, 64, 64])
        self.assertEqual(states, ['TRACK'] * 3 + ['QUIET', 'RECOVER', 'RECOVER', 'TRACK'])
        self.assertEqual(self.before, diag._source_hashes(self.base))
        with self.assertRaises(FileExistsError):
            diag.prepare(self.old, self.root)

    def test_block_mismatched_base_and_preflight(self):
        scheduler = self.base / diag.SCHED
        scheduler.write_text(scheduler.read_text() + '\n')
        with self.assertRaises(ValueError):
            diag.prepare(self.old, self.root)
        self.assertFalse(self.root.exists())
        scheduler.write_text(scheduler.read_text()[:-1])
        diag.prepare(self.old, self.root)
        arm = 'quiet_full'
        with self.assertRaises(FileNotFoundError):
            diag.verified_runtime(self.root, arm)
        write(self.root / arm / 'strict.json', self.base_record)
        with self.assertRaises(ValueError):
            diag.verified_runtime(self.root, arm)
        pkg = self.mock_evidence(arm)
        (pkg / diag.MANAGER / 'controller.py').write_text('unexpected')
        with self.assertRaises(ValueError):
            diag.verified_runtime(self.root, arm)
        self.assertEqual(self.before, diag._source_hashes(self.base))

    def test_strict_launch_uses_private_preflight_and_package(self):
        diag.prepare(self.old, self.root)
        arm = 'recover_regular'
        folder = self.root / arm
        with patch.object(diag.subprocess, 'run', side_effect=lambda *a, **k: self.mock_evidence(arm)) as job:
            diag.strict(self.root, arm)
        argv = job.call_args.args[0]
        self.assertIn(str(folder / 'code/B300/preflight.py'), argv)
        self.assertIn('--strict', argv)
        self.assertEqual(job.call_args.kwargs['env']['PYTHONPATH'], str(folder / 'python'))
        self.assertEqual(argv[-1], str(folder / 'strict.json'))
        with self.assertRaises(FileExistsError):
            diag.strict(self.root, arm)

    def test_eight_rank_load_proof_and_rejection(self):
        diag.prepare(self.old, self.root)
        log = self.root / 'server.log'
        for arm in diag.ARMS:
            pkg = self.mock_evidence(arm)
            with self.assertLogs('sglang.srt.managers.pb_oeplb.controller', level='INFO') as captured:
                load(pkg / diag.SCHED)(8, 64, 8)
            marker = captured.records[0].getMessage()
            lines = [f'[2026-12-24 TP{i} EP{i}] {marker}\n'
                     f'[2026-12-24 TP{i} EP{i}] [AERO] TRACK: window=64 recovery=8 budget=300 min_swaps=8\n'
                     for i in range(8)]
            log.write_text(''.join(lines))
            evidence = diag.verify_log(self.root, arm, log)
            self.assertEqual(evidence['loaded_ranks'], list(range(8)))
            self.assertEqual(evidence['effective_recovery'], 8 if arm == 'quiet_full' else 64)
            for bad in (lines[:-1], lines + lines[:1], [lines[0].replace('budget=300', 'budget=30')] + lines[1:],
                        [lines[0].replace('scheduler_sha256=', 'scheduler_sha256=invalid')] + lines[1:]):
                log.write_text(''.join(bad))
                with self.assertRaises(ValueError):
                    diag.verify_log(self.root, arm, log)


if __name__ == '__main__':
    unittest.main()
