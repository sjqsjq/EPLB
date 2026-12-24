"""CPU-only LOCAL-095. Match two native runs to six retained Qwen dual-stream arms.

From the checkout root:
python3 -B B300/local095_pairs.py --private "$PRIVATE" --work "$WORK" --out "$NEW_OUT"
Repeat --private for split archives. No original run is modified or started.
"""
import argparse
from itertools import combinations
import json
import math
import re
from pathlib import Path

import client
import engine
import export
from qwen_local083_modes import save
from qwen_local084_followup_controls import path as control_path
from qwen_local090_controls import KV, RUNTIME_KEYS, audit_ranks, phases

# Public LOCAL-084/093/094 summaries fix these values before the native runs.
COUNT = 8192
WORKLOAD = 'f52ddc22e7cba727ea53fd773d96fb3841744b9dae118157ba23d87d1a35e659'
REVISION = '39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35'
INDEX = 'e03d4abec9611fca05844d2c8b5a08318ddc3c86acfb9481a0ef5692bf76e6d6'
NATIVE = ('identity', 'repeat')
WINDOWS = {'fixed16': 16, 'fixed32': 32, 'fixed64': 64,
           'aero': 16, 'adaptive32': 32, 'adaptive64': 64}


def locate(mode, private, work):
    if mode in NATIVE:
        return work / f'q235-local095-{mode}-01'
    name = control_path(Path('.'), 'prover_book', mode, 32).name
    candidates = {p.resolve() for parent in private
                  for p in [parent if parent.name == name else parent / name]
                  if any((p / 'runs').glob('*/done.json'))}
    if len(candidates) != 1:
        raise ValueError(f'{mode}: expected one completed archive, got {len(candidates)}')
    return candidates.pop()


def verify_policy(folder, row, mode):
    log = folder / 'server.log'
    native = mode in NATIVE
    audit = engine.audit(log, 'identity' if native else 'aero')
    # The same server-log scan checks per-rank pool size and actual policy below.
    by_rank = {str(rank): [] for rank in range(8)}
    with log.open(errors='replace') as f:
        for line in f:
            if rank := engine._RANK.search(line):
                if rank[1] not in by_rank:
                    raise ValueError(f'{mode}: unexpected EP rank')
                by_rank[rank[1]].append(line)
    for local in by_rank.values():
        counts = [int(m[1]) for line in local
                  if (m := re.search(r'KV Cache is allocated\. #tokens: (\d+)', line))]
        if counts != [KV]:
            raise ValueError(f'{mode}: missing, duplicate or mismatched rank KV capacity')
    if (not audit['active'] or any(row[k] != audit[k] for k in export.CHECKS)
            or any(row[state] != audit['states'].get(state, 0)
                   for state in ('TRACK', 'RECOVER', 'QUIET', 'FIXED'))):
        raise ValueError(f'{mode}: backend, counters or rank KV capacity differs')
    if native:
        if any(row[k] for k in ('windows', 'searches', 'issued_plans', 'commits', 'eplb_updates')):
            raise ValueError(f'{mode}: native run contains placement activity')
        return
    audit_ranks(log, row)
    fixed = mode.startswith('fixed')
    if (row['alignment'] != 128 or not row['windows'] or
            row['FIXED'] != (row['windows'] if fixed else 0)):
        raise ValueError(f'{mode}: actual alignment or controller differs')
    expected = f'TRACK: window={WINDOWS[mode]} recovery=8 budget=300 min_swaps=8'
    for rank, local in by_rank.items():
        policies = [line for line in local if 'TRACK: window=' in line]
        if (not policies or any(expected not in line for line in policies)
                or (not fixed and any('[B300] variant=fixed' in line for line in local))):
            raise ValueError(f'{mode}: wrong window, search budget or policy on EP{rank}')


def read(root, mode):
    done, = (root / 'runs').glob('*/done.json')
    row, outputs, _ = export.read_run(done)  # validates all digests and ordered input identities
    manifest = json.loads((root / 'manifest.json').read_text())
    runtime = {k: manifest[k] for k in RUNTIME_KEYS}
    config = runtime['config']
    method = 'aero' if mode.startswith('adaptive') else mode
    expected = dict(model_id='q235', model_revision=REVISION, index_sha256=INDEX,
                    model_backend='deepep-fp8', suite='main', scenario='prover_book', method=method,
                    block=1, ep=8, staging_mib=4096, requests=COUNT, concurrency=128,
                    input_len=1024, output_len=32, probes=0, workload_sha256=WORKLOAD,
                    code_sha=manifest['code_sha'])
    if (any(row[k] != v for k, v in expected.items()) or not all(runtime.values())
            or config['index']['revision'] != REVISION or config['index']['index_sha256'] != INDEX
            or config['staging_mib'] != row['staging_mib']):
        raise ValueError(f'{mode}: wrong arm, deployment, frozen stream or model pin')
    if mode in NATIVE and (manifest.get('arm', mode) != mode or
                           manifest.get('workload_sha256', WORKLOAD) != WORKLOAD):
        raise ValueError(f'{mode}: incorrect LOCAL-095 native manifest')
    verify_policy(done.parent, row, mode)
    segments, ttft = phases(done.parent, row, mode)  # validates phase, index, shape, clock and drain
    with (done.parent / 'requests.jsonl').open() as f:
        records = [json.loads(line) for line in f]
    rebuilt = client.summarize(dict(count=COUNT, probes=0), records, dict(duration_s=row['duration_s']))
    if (any(rebuilt[k] != row[k] for k in (*export.LATENCY, 'merged_first_chunks'))
            or any(r['output_sha256'] != token_hash for r, token_hash in zip(records, outputs))):
        raise ValueError(f'{mode}: client statistics differ from actual requests')
    full = {k: row[k] for k in ('duration_s', 'requests_per_s', 'mean_ttft_ms', 'mean_tpot_ms')}
    full['valid_tpot'] = sum(r['tpot_ms'] is not None for r in records)
    full['p90_ttft_ms'] = ttft[math.ceil(.9 * COUNT) - 1]
    metrics = {'full': full}
    for segment in segments:
        values = sorted(r['ttft_ms'] for r in records if r['domain'] == segment['domain'])
        metrics[segment['domain']] = {k: segment[k] for k in full if k != 'p90_ttft_ms'}
        metrics[segment['domain']]['p90_ttft_ms'] = values[math.ceil(.9 * len(values)) - 1]
    return runtime, row, outputs, metrics


def pct(n, total):
    return 100 * n / total if total else None


def agreement(first, repeat, outputs):
    """Split outputs by native agreement, then count which reference each output matches."""
    if not len(first) == len(repeat) == len(outputs) or not first:
        raise ValueError('Unequal or empty output streams')
    stable = hits = match_first = match_repeat = neither = 0
    for a, b, x in zip(first, repeat, outputs):
        if a == b:
            stable += 1
            hits += x == a
        elif x == a:
            match_first += 1
        elif x == b:
            match_repeat += 1
        else:
            neither += 1
    return dict(requests=len(first), native_agree=stable, native_disagree=len(first)-stable,
                agreeing_native_match=hits, agreeing_native_different=stable-hits,
                agreeing_native_match_pct=pct(hits, stable),
                disagreement_match_first=match_first, disagreement_match_repeat=match_repeat,
                disagreement_match_neither=neither, exact_first=hits+match_first,
                exact_repeat=hits+match_repeat, different_from_both=stable-hits+neither)


def compare(mode, ref, outputs, stats):
    x, y = stats[mode], stats[ref]
    matches = sum(a == b for a, b in zip(outputs[mode], outputs[ref]))
    result = dict(method=mode, baseline=ref, requests=len(outputs[ref]), matching_requests=matches,
                  agreement_pct=pct(matches, len(outputs[ref])),
                  throughput_gain_pct=100*(x['requests_per_s']/y['requests_per_s']-1))
    for key in ('duration_s', 'mean_ttft_ms', 'p90_ttft_ms', 'mean_tpot_ms'):
        usable = y[key] and x[key] is not None
        if key == 'mean_tpot_ms':
            usable = usable and x['valid_tpot'] == y['valid_tpot'] == len(outputs[ref])
        result[key + '_reduction_pct'] = 100*(1-x[key]/y[key]) if usable else None
    return result


def report(private, work, out):
    if out.exists():
        raise FileExistsError('Choose a fresh --out directory')
    modes = (*NATIVE, *WINDOWS)
    arms = {}
    for mode in modes:
        root = locate(mode, private, work)
        arms[mode] = read(root, mode)
        if arms[mode][0] != arms['identity'][0]:
            raise ValueError(f'{mode}: runtime source, configuration or strict preflight differs')
    summaries, pairs = [], []
    for scope, lo, hi in [('full', 0, COUNT), ('prover', 0, COUNT//2), ('book', COUNT//2, COUNT)]:
        outputs = {m: arms[m][2][lo:hi] for m in modes}
        stats = {m: arms[m][3][scope] for m in modes}
        for mode in modes:
            row = arms[mode][1]
            summaries.append(dict(scope=scope, arm=mode, code_sha=row['code_sha'], kv_tokens=KV,
                                  **stats[mode], **agreement(outputs['identity'], outputs['repeat'], outputs[mode])))
        for ref, mode in combinations(modes, 2):
            pairs.append(dict(scope=scope, **compare(mode, ref, outputs, stats)))
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'summary.csv', summaries)
    save(out / 'pairs.csv', pairs)
    (out / 'provenance.md').write_text(
        'LOCAL-095 CPU audit of two native and six archived Qwen3-235B runs. '
        'One service run per arm, EP8, C128, 1024/32, 4096 Prover then 4096 BookCorpus after drain. '
        'Same model pin, ordered workload, runtime manifest, strict sources and 990336 KV tokens per rank. '
        'Controller arms use a 300-step budget and minimum 8 swaps. Identity and repeat do no planning. '
        'LOCAL-084 aero is Adaptive16, fixed16/32/64 are controls. LOCAL-093 adaptive64 and '
        'LOCAL-094 adaptive32 are sensitivity checks. LOCAL-095 Identity is the reference, repeat measures '
        'native variability. Driver revisions differ. No randomized interleaving or repeated policy trials. '
        'Full timing uses the client clock. Phases span first send to final completion within each domain. '
        'Percentages use the named baseline. Positive time reductions and throughput gains are improvements. '
        'Exact agreement compares whole 32-token output digests by request index. Within the native-agreeing '
        'subset the denominator is native_agree. Undefined rates are blank. Counts alone identify neither '
        'quality nor numerical causes. No request, token, per-request hash, path or raw log is exported.\n')
    return len(summaries), len(pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private', type=Path, action='append', required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print('summary rows, pair rows:', *report(args.private, args.work, args.out))
