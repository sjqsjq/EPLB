"""Isolated Q235 LOCAL-095 scheduler controls. No edits to the deployment.

From the B300 checkout, using the original Q235 image, CUDA paths and env.sh:
  python3 -B B300/local095_diagnostics.py prepare --private "$OLD" --out "$RT"
  python3 -B B300/local095_diagnostics.py strict --root "$RT" --arm quiet_full
  python3 -B B300/local095_diagnostics.py strict --root "$RT" --arm recover_regular
  python3 -B B300/local095_diagnostics.py verify --root "$RT" --arm quiet_full --log "$LOG"
Prepare is CPU-only. Run each strict separately inside the authorized GPU queue
under both existing locks and its external deadline. An existing output directory
or strict attempt is never reused for writing. Keep each private manifest, diff and
strict.json off Git. The serving driver must call verified_runtime(root, arm), use
PYTHONPATH=str(package.parent), PYTHONDONTWRITEBYTECODE=1, AERO_REGULAR_WINDOW=64,
AERO_RECOVERY_WINDOW=8, AERO_EXPERIMENT_VARIANT='', then verify_log(root, arm, log).
The second arm overrides only the RECOVER getter (effective 64, configured 8).
The common startup probe inspects a shallow copy, never advances the live policy.
Normal all-rank weight, KV, request and migration checks remain mandatory.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

if __package__:
    from . import preflight
else:
    import preflight

HERE = Path(__file__).resolve().parent
MANAGER = 'srt/managers/pb_oeplb/'
SCHED = MANAGER + 'paper_scheduler.py'
ARMS = ('quiet_full', 'recover_regular')
CHANGES = {
    'quiet_full': ('return 4 if self.state == "QUIET" else 1', 'return 1'),
    'recover_regular': ('return self.recovery_window if self.state == "RECOVER" else self.regular_window',
                        'return self.regular_window'),
}
TAG = '[AERO-LOCAL095]'
RANK = re.compile(r'\bEP(\d+)(?: PID\d+)?\]')
PROBE = '''
        import copy, hashlib, logging
        from pathlib import Path
        probe = copy.copy(self)
        probe.state = "QUIET"
        quiet = probe.sample_interval
        probe.state = "RECOVER"
        logging.getLogger("sglang.srt.managers.pb_oeplb.controller").info(
            "[AERO-LOCAL095] arm=ARM_NAME scheduler_sha256=%s quiet_interval=%d "
            "regular=%d configured_recovery=%d effective_recovery=%d",
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), quiet,
            self.window_size, self.recovery_window, probe.window_size)
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def modified(original, arm):
    old, new = CHANGES[arm]
    anchor = '        self._recovery_windows = 0\n\n    @property\n    def sample_interval'
    if original.count(old) != 1 or original.count(anchor) != 1 or TAG in original:
        raise ValueError('Unexpected scheduler or already patched')
    text = original.replace(old, new).replace(
        anchor, anchor.replace('\n\n', '\n' + PROBE.replace('ARM_NAME', arm) + '\n', 1))
    compile(text, SCHED, 'exec')
    return text


def _source_hashes(package):
    return preflight.source_audit(package, package / MANAGER)


def _passed(doc):
    if (doc.get('strict') is not True or doc.get('status') != 'passed'
            or doc.get('model', {}).get('model_id') != 'q235'
            or doc.get('grouped_fp8_probe') != 'ok' or doc.get('native_rmsnorm_probe') != 'ok'
            or doc.get('versions', {}).get('sglang') != preflight.VERSION):
        raise ValueError('Expected a successful strict Q235 preflight, including both native probes')


def _diff(before, after):
    return ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                        fromfile='base/' + SCHED, tofile='control/' + SCHED))


def prepare(private, out):
    private, out = Path(private).resolve(strict=True), Path(out).resolve()
    base_path = private / 'q235.route-production.strict.json'
    base = read(base_path)
    _passed(base)
    package = Path(base['active_sglang']).resolve(strict=True)
    original = (package / SCHED).read_text()
    if (package.name != 'sglang' or _source_hashes(package) != base['source_sha256']
            or sha(package / SCHED) != sha(HERE.parent / 'OEPLB/src/paper_scheduler.py')):
        raise ValueError('Base SGLang deployment differs from the verified Q235 scheduler or strict hooks')
    model = read(private / 'q235-prover-book-256-fixed16/manifest.json')['config']['model']
    if not Path(model).is_absolute():
        raise ValueError('Expected an absolute model path')
    if out.is_relative_to(HERE.parent) or out.is_relative_to(package.parent):
        raise ValueError('Use a fresh private directory outside the checkout and live runtime')
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for arm in ARMS:
        folder = out / arm
        pkg = folder / 'python/sglang'
        code = folder / 'code'
        ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo')
        # Dereference links and copy bytes, including the rebuilt SM103 kernel.
        # Never write through a symlink or hard link to the production tree.
        for name in ('sglang', 'sgl_kernel', 'sglang-0.5.6.post2.dist-info'):
            shutil.copytree(package.parent / name, pkg.parent / name, ignore=ignore)
        if _source_hashes(pkg) != base['source_sha256']:
            raise ValueError('Copy differs from the base preflight')
        changed = modified(original, arm)
        (pkg / SCHED).write_text(changed)
        (folder / 'scheduler.diff').write_text(_diff(original, changed))
        # preflight.py checks the installed manager against REPO/OEPLB/src.
        # Its REPO is this arm's read-only reference copy, not the live checkout.
        (code / 'B300').mkdir(parents=True)
        for name in ('preflight.py', 'models.py'):
            shutil.copyfile(HERE / name, code / 'B300' / name)
        shutil.copytree(pkg / MANAGER, code / 'OEPLB/src', ignore=ignore)
        hashes = preflight.source_audit(pkg, code / 'OEPLB/src')
        if {k for k, v in hashes.items() if v != base['source_sha256'][k]} != {SCHED}:
            raise ValueError('Only the scheduler file may change')
        manifest = dict(arm=arm, base_strict=str(base_path), base_strict_sha256=sha(base_path),
                        base_strict_source_sha256=base['source_sha256'], model=model,
                        source_sha256=hashes, active_sglang=str(pkg),
                        diff_sha256=sha(folder / 'scheduler.diff'))
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if _source_hashes(package) != base['source_sha256']:
        raise ValueError('Base deployment changed during copy')


def _check(root, arm):
    if arm not in ARMS:
        raise ValueError('Unknown LOCAL-095 control')
    folder = Path(root).resolve(strict=True) / arm
    manifest = read(folder / 'manifest.json')
    pkg = folder / 'python/sglang'
    base_path = Path(manifest['base_strict'])
    base = read(base_path)
    _passed(base)
    original = Path(base['active_sglang']) / SCHED
    before = original.read_text()
    expected = modified(before, arm)
    if (manifest['arm'] != arm or pkg.resolve() != pkg or str(pkg) != manifest['active_sglang']
            or sha(base_path) != manifest['base_strict_sha256']
            or sha(original) != base['source_sha256'][SCHED]
            or base['source_sha256'] != manifest['base_strict_source_sha256']
            or sha(folder / 'scheduler.diff') != manifest['diff_sha256']
            or (folder / 'scheduler.diff').read_text() != _diff(before, expected)
            or (pkg / SCHED).read_text() != expected):
        raise ValueError('Runtime is not the requested isolated control')
    for name in ('preflight.py', 'models.py'):
        if sha(folder / 'code/B300' / name) != sha(HERE / name):
            raise ValueError('Preflight code changed')
    hashes = preflight.source_audit(pkg, folder / 'code/OEPLB/src')
    if hashes != manifest['source_sha256'] or hashes != dict(base['source_sha256'], **{SCHED: sha(pkg / SCHED)}):
        raise ValueError('Unexpected source change outside the one approved scheduler diff')
    return folder, pkg, manifest, base


def verified_runtime(root, arm):
    """Return (strict evidence, package directory), or fail before service launch."""
    folder, pkg, manifest, base = _check(root, arm)
    checked = read(folder / 'strict.json')
    _passed(checked)
    if (Path(checked['active_sglang']).resolve() != pkg
            or checked['source_sha256'] != manifest['source_sha256']
            or any(checked[k] != base[k] for k in ('model', 'versions', 'dispatch_alignment',
                                                    'compute_capabilities', 'grouped_fp8_geometry'))):
        raise ValueError('Strict preflight imported a different runtime, model, geometry or build')
    return checked, pkg


def strict(root, arm):
    folder, pkg, manifest, _ = _check(root, arm)
    # This exclusive claim prevents accidental reruns over prior evidence.
    if (folder / 'strict.json').exists():
        raise FileExistsError('Strict record already present')
    (folder / 'strict.started').touch(exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(pkg.parent), PYTHONDONTWRITEBYTECODE='1',
               SGLANG_ENABLE_JIT_DEEPGEMM='1', SGLANG_CUTLASS_MOE='0')
    subprocess.run([sys.executable, '-B', str(folder / 'code/B300/preflight.py'),
                    '--strict', '--model-id', 'q235', '--model', manifest['model'],
                    '--out', str(folder / 'strict.json')], check=True, env=env, cwd=folder)
    verified_runtime(root, arm)


def verify_log(root, arm, server_log, regular=64, recovery=8):
    """Return only non-sensitive runtime evidence. Other service checks are separate."""
    checked, _ = verified_runtime(root, arm)
    if (regular, recovery) != (64, 8):
        raise ValueError('The matched LOCAL-095 control requires configured 64/8')
    digest = checked['source_sha256'][SCHED]
    quiet = 1 if arm == 'quiet_full' else 4
    effective = regular if arm == 'recover_regular' else recovery
    marker = (f'{TAG} arm={arm} scheduler_sha256={digest} quiet_interval={quiet} '
              f'regular={regular} configured_recovery={recovery} effective_recovery={effective}')
    header = f'[AERO] TRACK: window={regular} recovery={recovery} budget=300 min_swaps=8'
    seen, configs = [], []
    with Path(server_log).open(errors='replace') as stream:
        for line in stream:
            if '[B300] variant=' in line:
                raise ValueError('Fixed policy active during an adaptive control')
            for key, expected, dest in ((TAG, marker, seen), ('[AERO] TRACK:', header, configs)):
                if key in line:
                    rank = RANK.search(line)
                    if rank is None or line[line.index(key):].strip() != expected:
                        raise ValueError('Unexpected rank, policy or runtime marker')
                    dest.append(int(rank[1]))
    if sorted(seen) != list(range(8)) or sorted(configs) != list(range(8)):
        raise ValueError('Need exactly one matching scheduler and TRACK record per EP rank')
    return dict(arm=arm, loaded_ranks=sorted(seen), scheduler_sha256=digest,
                quiet_interval=quiet, regular_window=regular,
                configured_recovery=recovery, effective_recovery=effective)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--private', required=True, type=Path)
    prep.add_argument('--out', required=True, type=Path)
    for action in ('strict', 'verify'):
        command = commands.add_parser(action)
        command.add_argument('--root', required=True, type=Path)
        command.add_argument('--arm', required=True, choices=ARMS)
        if action == 'verify':
            command.add_argument('--log', required=True, type=Path)
    a = parser.parse_args()
    os.umask(0o077)
    if a.action == 'prepare':
        prepare(a.private, a.out)
        print('Prepared two independent private copies. Each still needs its own GPU strict preflight.')
    elif a.action == 'strict':
        strict(a.root, a.arm)
        print(f'{a.arm}: strict passed. Verify all eight worker logs after service.')
    else:
        print(json.dumps(verify_log(a.root, a.arm, a.log)))


if __name__ == '__main__':
    main()
