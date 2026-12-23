"""Bounded native V3 and GLM correctness pilots with retained original-layout references."""
import argparse
import math
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

import run
from model_fixed_cohort import one_arm, traces
from model_native_budget_flash import BUDGET, LAYERS, patch_runtime, fixed_gate, report_fixed
from models import MODELS

CASES = {
    'v3': ('04', '05', 'v3-fixed-cohort-pinned-runtime-04', '03'),
    'glm53': ('01', '05', 'glm53-fixed-cohort-runtime-01', '04'),
}


LATE_SESSIONS = {'v3': '07', 'glm53': '06'}


def paths(root, mid, late=False):
    old, new, runtime, formal = CASES[mid]
    if late:
        new = LATE_SESSIONS[mid]
    private = (root / 'private').resolve()
    return (private, private / f'{mid}-fixed-cohort-{old}', private / f'{mid}-fixed-cohort-{new}',
            private / runtime, private / f'{mid}-fixed-cohort-{formal}')


def prepare(root, mid, late=False):
    _, original, folder, runtime, formal = paths(root, mid, late)
    if folder.exists():
        raise FileExistsError('Preserve previous bounded diagnostic')
    config = run.read(original / 'cohorts.json')
    members = traces(original / 'identity')[3]
    base = run.read(original / 'identity/outputs.json')
    expected = len(config['cohorts']) * 8
    tags = {('trace-' if i in config['traced'] else 'batch-') + str(i) for i in config['cohorts']}
    if len(base) != expected or set(members) != tags:
        raise ValueError('Incomplete original fixed Identity')
    for arm in ('identity', 'repeat', 'blocked'):
        path = original / arm
        if not (path / 'done.json').exists():
            raise ValueError('Original native control not complete')
        outputs = run.read(path / 'outputs.json')
        actual = traces(path)[3]
        if (len(outputs) != expected or set(actual) != tags or any(
            (a['index'], a['input_sha256'], a['output_sha256']) !=
            (b['index'], b['input_sha256'], b['output_sha256'])
            for a, b in zip(outputs, base)
        ) or any(actual[tag] != members[tag]
                 or not all(all(v is not None for v in step) for step in actual[tag]) for tag in tags)):
            raise ValueError('Prior native controls disagree in actual fixed batches')
        audit = run.read(path / 'audit.json')
        if audit['commits'] or audit['issued_pairs'] or (arm == 'blocked' and not audit['searches']):
            raise ValueError('Invalid native or blocked reference')
    folder.mkdir()
    run.write(folder / 'cohorts.json', config)
    spec = MODELS[mid]
    floor = spec.layers - math.ceil(spec.moe_layers * .25) if late else None
    policy = patch_runtime(runtime, folder / 'fixed-runtime', legacy=mid == 'v3', layer_floor=floor)
    established = run.read(formal / 'manifest.json')
    run.write(folder / 'manifest.json', dict(model=mid, budget=BUDGET, layer_cap=LAYERS, physical_layer_floor=floor,
              model_revision=established['model_revision'], index_sha256=established['index_sha256'],
              runtime_version=established['runtime_version'], source_native_reference=original.name,
              source_runtime_hashes=policy, verified_reference_cohorts=len(tags),
              verified_reference_outputs=expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'fixed', 'report'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--model', choices=CASES, required=True)
    parser.add_argument('--until')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--late', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    private, original, folder, _, _ = paths(args.root, args.model, args.late)
    if args.action == 'prepare':
        prepare(args.root, args.model, args.late)
    elif args.action == 'report':
        report_fixed(folder, args.out, reference=f'{args.model} native DeepEP',
                     scope='all previously matched fixed cohorts across Prover and Book')
        if args.late:
            with (args.out / 'provenance.md').open('a') as fp:
                fp.write('Only the last quarter of model layers is eligible for planning; actual selected IDs must obey the recorded layer floor.\n')
    else:
        def interrupted(*_):
            raise TimeoutError('Native bounded pilot interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        end = run.deadline(args.until)
        if end - time.time() < 8100:
            raise RuntimeError('Startup reserve reached')
        config = run.read(folder / 'cohorts.json')
        manifest = run.read(folder / 'manifest.json')
        manifest['driver_sha256_at_execution'] = run.sha(Path(__file__))
        run.write(folder / 'manifest.json', manifest)
        fixed_args = SimpleNamespace(root=args.root, model=args.model, session=LATE_SESSIONS[args.model] if args.late else CASES[args.model][1],
                                     port=31400, reduction='native', pinned=True, flash_deterministic=False)
        stream = private / f'{args.model}-dual-input-01/prover_book-2048-1024-1.jsonl'
        try:
            one_arm(fixed_args, folder, folder / 'fixed-runtime', 'aero', config, stream, end)
        except Exception:
            if (folder / 'aero/server.log').is_file():
                fixed_gate(args.root, folder, original)
            raise
        if not fixed_gate(args.root, folder, original):
            raise RuntimeError('Native bounded fixed output or real migration gate failed')


if __name__ == '__main__':
    main()
