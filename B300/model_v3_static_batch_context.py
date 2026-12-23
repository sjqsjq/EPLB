"""Inspect saved prefill geometry around actual V3 static output differences."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from engine import _RANK
from model_formal_arm_report import write_csv


ARMS = {
    'identity': 'v3-fixed-cohort-06/prover-identity',
    'repeat': 'v3-fixed-cohort-06/prover-repeat',
    'static': 'v3-static-fit-no-replica-01/static',
}
PREFILL = re.compile(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)')


def report(root, out):
    private = (root / 'private').resolve()
    records = {}
    summaries = {}
    for arm, label in ARMS.items():
        folder = private / label
        records[arm] = [json.loads(line) for line in (folder / 'requests.jsonl').open()]
        summaries[arm] = json.loads((folder / 'summary.json').read_text())
        if len(records[arm]) != 4096 or any('error' in r for r in records[arm]):
            raise ValueError('Missing completed formal requests')
    differences = []
    for index, (native, repeat, static) in enumerate(zip(*records.values())):
        if any((r['index'], r['input_sha256'], r['output_tokens']) !=
               (index, native['input_sha256'], native['output_tokens']) for r in (native, repeat, static)):
            raise ValueError('Ordered input or output-length mismatch')
        if native['output_sha256'] != repeat['output_sha256']:
            raise ValueError('Native controls disagree')
        if native['output_sha256'] != static['output_sha256']:
            differences.append(index)
    if len(differences) != 24:
        raise ValueError('Unexpected static difference count')

    contexts, geometry, configs, clients = [], [], [], []
    for arm, label in ARMS.items():
        folder = private / label
        start = summaries[arm]['start_unix_ns'] / 1e9
        end = summaries[arm]['end_unix_ns'] / 1e9
        events = {rank: [] for rank in range(8)}
        config = {}
        trace_lines = 0
        for line in (folder / 'server.log').open(errors='replace'):
            if 'chunked_prefill_size=' in line and not config:
                for name in ('chunked_prefill_size', 'max_prefill_tokens', 'dp_size', 'tp_size', 'ep_size'):
                    match = re.search(rf'\b{name}=(\d+)', line)
                    if match:
                        config[name] = int(match[1])
            if '[B300]' in line and re.search(r'cohort|membership|batch', line, re.I):
                trace_lines += 1
            rank, shape = _RANK.search(line), PREFILL.search(line)
            if rank and shape:
                second = datetime.strptime(line[1:20], '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()
                events[int(rank[1])].append((second, tuple(map(int, shape.groups()))))
        if any(not entries for entries in events.values()) or len(config) != 5:
            raise ValueError('Missing rank-local prefill logs or recorded chunk configuration')
        configs.append(dict(arm=arm, **config, candidate_trace_marker_lines=trace_lines,
                            exact_request_to_rank_forward_membership_available=False))
        for rank, entries in events.items():
            # Timestamp precision is one second, so boundary seconds can include probes.
            counts = Counter(shape for second, shape in entries if second <= end and second + 1 >= start)
            for shape, count in sorted(counts.items()):
                geometry.append(dict(arm=arm, rank=rank, new_sequences=shape[0], new_tokens=shape[1],
                                     cached_tokens=shape[2], overlapping_measurement_log_count=count))
        for index in differences:
            row = records[arm][index]
            clients.append(dict(arm=arm, index=index, start_s=row['start_s'], end_s=row['end_s'],
                                input_tokens=row['input_tokens'], cached_tokens=row['cached_tokens'],
                                first_output_chunk_tokens=row['first_chunk_tokens']))
            for rank, entries in events.items():
                candidates = [shape for second, shape in entries
                              if second <= start + row['end_s'] and second + 1 >= start + row['start_s']]
                counts = Counter(candidates)
                contexts.append(dict(arm=arm, index=index, rank=rank, candidate_log_count=len(candidates),
                                     candidate_shapes=';'.join(f'{s[0]}/{s[1]}/{s[2]}:{n}' for s, n in sorted(counts.items())),
                                     exact_batch_membership_known=False, actual_request_chunk_partition_known=False))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'configuration.csv', configs)
    write_csv(out / 'measurement_geometry.csv', geometry)
    write_csv(out / 'mismatch_candidate_batches.csv', contexts)
    write_csv(out / 'mismatch_client_context.csv', clients)
    (out / 'provenance.md').write_text(
        'All 4096 ordered request identities and output lengths were checked across the two exact native controls and the '
        'frozen static arm. The 24 actual static-only differences were located using private output hashes. '\
        'Server prefill logs contain rank-local new sequence, new token and cache token counts with one-second timestamps. '\
        'Candidate logs overlap each request send-to-completion window conservatively; this does not establish the rank, '\
        'membership, chunk boundaries, or global forward order of that request. Shape entries are new sequences/new '\
        'tokens/cached tokens:count. Logs overlapping measurement boundary seconds may include probes. The client first '\
        'output chunk is not a prefill partition. Exact per-request membership and prefill partition remain unknown. '\
        'No raw request identifiers, hashes or text are exported.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report(args.root, args.out)
