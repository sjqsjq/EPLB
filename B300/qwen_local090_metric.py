"""Long-output single-domain raw-load control against retained padded AERO."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile

import engine
import export
import run
from patch_route_raw_production import patch
from qwen_local083_modes import save, setup


def validate(private, work):
    strict, base, previous, model = setup(private)
    raw = private / 'local060-raw-runtime/python/sglang'
    names = ('config.py', 'controller.py')
    prefix = 'srt/managers/pb_oeplb/'
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        code = Path(tmp) / 'OEPLB/src'
        code.mkdir(parents=True)
        package = Path(tmp) / 'package'
        (package / prefix).mkdir(parents=True)
        for name in names:
            shutil.copyfile(base / prefix / name, code / name)
        patch(Path(tmp), package)
        for name in names:
            if run.sha(package / prefix / name) != run.sha(raw / prefix / name):
                raise ValueError('Existing raw control differs from the exact production patch')
    hashes = {name: run.sha(raw / name) for name in strict['source_sha256']}
    changed = {name for name, digest in hashes.items()
               if digest != strict['source_sha256'][name]}
    if changed != {prefix + name for name in names}:
        raise ValueError('Unexpected source change in raw runtime')
    for name in ('sgl_kernel', 'sglang-0.5.6.post2.dist-info'):
        if (raw.parent / name).resolve() != (base.parent / name).resolve():
            raise ValueError('Raw control does not use the same kernel and package metadata')
    return strict, raw, hashes, previous, model


def execute(a):
    strict, raw, hashes, previous, model = validate(a.private, a.work)
    end = run.deadline(a.until)
    if end - run.time.time() < 2100 or shutil.disk_usage(a.work).free < 1024**3:
        raise RuntimeError('Insufficient time or ordinary disk space')
    root = a.work / f'q235-local090-{a.domain}-raw-32'
    root.mkdir(exist_ok=False)
    a.model = model
    job = run.Trial('main', 8, 4096, 1024, 32, 128, 1, a.domain, 'aero')
    source = a.private / 'q235-02/inputs' / job.stream
    if run.sha(source) != source.with_suffix('.sha256').read_text().strip():
        raise ValueError('Frozen stream changed')
    (root / 'inputs').mkdir()
    for suffix in ('.jsonl', '.sha256', '.metadata.json'):
        src = source.with_suffix(suffix)
        shutil.copyfile(src, root / 'inputs' / src.name)
    os.environ.update(PYTHONPATH=str(raw.parent), PYTHONDONTWRITEBYTECODE='1',
                      AERO_PREPARE_INDICES='1', AERO_REUSE_IPC='1',
                      AERO_VERIFY_MIGRATION_BYTES='0', AERO_IPC_CACHE_ROUND='1',
                      AERO_FORWARD_EVENT='0', AERO_PREBUILD_IPC='0',
                      AERO_PROFILE_MIGRATION='1', AERO_FIRST_WAVE_TRACE='0',
                      AERO_WINDOW_PHASE_TRACE='0', AERO_LATE_ROUTE_PREPARE_ROWS='8',
                      AERO_RAW_PLANNER='1')
    manifest = dict(created=run.utc(), code_sha=subprocess.check_output(
        ['git', 'log', '-1', '--format=%H', '--', 'B300/qwen_local090_metric.py'], text=True).strip(),
        end=end, runtime_code_sha=previous['code_sha'], config=previous['config'],
        strict_source_sha256=strict['source_sha256'], raw_source_sha256=hashes,
        planner_metric='raw', reference=f'q235-local084-{a.domain}-aero-32')
    run.write(root / 'manifest.json', manifest)
    original = run.command

    def command(job, model, port):
        kind, argv, env = original(job, model, port)
        argv.extend(('--max-total-tokens', '990336'))
        env['AERO_RAW_PLANNER'] = '1'
        return kind, argv, env

    run.command = command
    run.event(root, 'starting', trial=job.key)
    try:
        run.run_one(a, root, job, manifest)
    except BaseException as exc:
        run.event(root, 'failed', trial=job.key, error=type(exc).__name__)
        raise
    finally:
        run.command = original


def evidence(done, metric):
    item = export.read_run(done)
    row = item[0]
    log = done.parent / 'server.log'
    actual = engine.audit(log, 'aero')
    if not actual['active'] or any(row[k] != actual[k] for k in export.CHECKS):
        raise ValueError('Backend audit differs')
    ranks = []
    expected = None
    lines = log.read_text(errors='replace').splitlines()
    marker = ('[AERO-PLANNER-CONTROL] metric=raw collection=padded threshold_block=1'
              if metric == 'raw' else 'planner work metric: fixed (mode=padded, alignment=128)')
    for rank in range(8):
        local = [line for line in lines if f' EP{rank}]' in line]
        kv = [int(m[1]) for line in local if (m := re.search(r'KV Cache is allocated\. #tokens: (\d+)', line))]
        issues = [(int(m[1]), int(m[2])) for line in local if (m := engine._ISSUE.search(line))]
        commits = [(int(m[1]), int(m[3])) for line in local if (m := engine._COMMIT.search(line))]
        if (kv != [990336] or not any(marker in line for line in local)
                or not any('qwen audit passed' in line for line in local)
                or not any('TRACK: window=16 recovery=8 budget=300 min_swaps=8' in line for line in local)
                or commits != [(n, sum(count for _, count in issues[:i+1]))
                               for i, (_, n) in enumerate(issues)]
                or (expected is not None and issues != expected)):
            raise ValueError('Rank policy, KV or commit evidence differs')
        expected = issues
        ranks.append(dict(metric=metric, rank=rank, kv_tokens=kv[0], commits=len(commits),
                          pairs=sum(n for _, n in issues)))
    if len(expected) != row['commits'] or sum(n for _, n in expected) != row['committed_pairs']:
        raise ValueError('Actual all-rank counts differ')
    return item, ranks


def report(a):
    root = a.work / f'q235-local090-{a.domain}-raw-32'
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    done = root / f'runs/main-{a.domain}-01-aero/done.json'
    if not done.is_file():
        status = run.read(root / 'status.json') if (root / 'status.json').is_file() else {}
        (out / 'provenance.md').write_text(f'Raw control incomplete: {status.get("action", "preflight_failed")}. Private evidence retained.\n')
        print(json.dumps(dict(actual_complete=False, status=status.get('action', 'preflight_failed'))))
        return
    ref = a.private / f'q235-local084-{a.domain}-aero-32'
    baseline = ref / f'runs/main-{a.domain}-01-aero/done.json'
    manifest, original = run.read(root / 'manifest.json'), run.read(ref / 'manifest.json')
    for key in ('runtime_code_sha', 'strict_source_sha256', 'config'):
        if manifest[key] != original[key]:
            raise ValueError('Retained padded reference differs from the validated base')
    raw, raw_ranks = evidence(done, 'raw')
    padded, padded_ranks = evidence(baseline, 'padded')
    raw_launch = run.read(done.parent / 'launch.json')
    padded_launch = run.read(baseline.parent / 'launch.json')
    if (raw_launch['argv'] != padded_launch['argv']
            or {key: value for key, value in raw_launch['overrides'].items()
                if key != 'AERO_RAW_PLANNER'} != padded_launch['overrides']
            or raw_launch['overrides']['AERO_RAW_PLANNER'] != '1'):
        raise ValueError('Raw and retained padded launch arguments differ beyond the metric')
    # The identical metric patch is deliberately absent in the retained padded
    # driver. Compare the actual frozen workload/config, retaining both SHAs.
    pair = export.compare((dict(raw[0], code_sha=padded[0]['code_sha']), raw[1], raw[2]), padded)
    pair.update(code_sha=raw[0]['code_sha'], reference_code_sha=padded[0]['code_sha'])
    save(out / 'summary.csv', [dict(padded[0], metric='padded'), dict(raw[0], metric='raw')])
    save(out / 'pairs.csv', [pair])
    save(out / 'rank-evidence.csv', padded_ranks + raw_ranks)
    save(out / 'windows.csv', [dict(zip(export.WINDOW_FIELDS, row)) for row in export.window_rows(done.parent, raw[0])])
    native_done = a.private / f'q235-02/runs/main-{a.domain}-01-identity/done.json'
    native = export.read_run(native_done)
    if any(native[0][key] != raw[0][key] for key in export.GROUP if key != 'code_sha'):
        raise ValueError('Native output comparison has different model or frozen inputs')
    native_kv = set(int(m[1]) for line in (native_done.parent / 'server.log').open(errors='replace')
                    if (m := re.search(r'KV Cache is allocated\. #tokens: (\d+)', line)))
    save(out / 'native-output-context.csv', [
        dict(metric=metric, requests=raw[0]['requests'],
             matching_native=sum(x == y for x, y in zip(item[1], native[1])),
             native_kv_matched=native_kv == {990336}, native_code_sha=native[0]['code_sha'])
        for metric, item in (('raw', raw), ('padded', padded))])
    (out / 'provenance.md').write_text(f'Actual EP8 C128 {a.domain} 1024/32, 4096 frozen inputs, same KV 990336, regular window 16 and 300 planning budget. Retained padded arm is LOCAL-084; the raw arm reuses the existing LOCAL-060 runtime, with exactly the validated raw planner patch in config/controller and the same pinned kernel. Raw collection remains padded, but planning uses raw token counts and block 1; padded planning uses aligned work and block 128. Timing is a cross-session paired observation, with output agreement and actual all-rank migration evidence recorded. Zero commits are reported as policy no-op, not online migration.\n')
    print(json.dumps(dict(actual_complete=True, requests=raw[0]['requests'], raw_req_s=raw[0]['requests_per_s'],
                          padded_req_s=padded[0]['requests_per_s'], matching_outputs=pair['matching_requests'],
                          raw_commits=raw[0]['commits'], padded_commits=padded[0]['commits'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('validate', 'run', 'report'))
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--until', default='2026-12-24T03:08:21Z')
    parser.add_argument('--port', type=int, default=31080)
    parser.add_argument('--domain', choices=('prover', 'book'), default='prover')
    parser.add_argument('--out', type=Path)
    parser.set_defaults(archive_reserve_seconds=900)
    a = parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: exit(143))
    if a.action == 'validate':
        validate(a.private, a.work)
        print('Raw runtime exactly reproduces the existing metric patch; base kernel and all 16 source hashes verified.')
    elif a.action == 'run':
        execute(a)
    else:
        report(a)


if __name__ == '__main__':
    main()
