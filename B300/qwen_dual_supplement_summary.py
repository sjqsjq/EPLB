"""Summarize the accepted dual-domain supplemental controls from actual runs."""
import argparse
import csv
from pathlib import Path

if __package__:
    from . import qwen_dual_supplement as supplement
else:
    import qwen_dual_supplement as supplement

pb, export = supplement.pb, supplement.export
METRICS = ('requests_per_s', 'mean_ttft_ms', 'p50_ttft_ms', 'p90_ttft_ms',
           'p95_ttft_ms', 'p99_ttft_ms')
PAIRS = [('static0', 'eplb0'), ('static8', 'eplb8'), ('static32', 'eplb32'),
         ('datafore', 'moetuner'), ('fixed16', 'fixed32'), ('fixed16', 'fixed64'),
         ('padded', 'raw')]
BOUNDS = {'full': (0, 8192), 'prover': (0, 4096), 'book': (4096, 8192)}


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def summarize(private, results, out):
    records, published, summaries = {}, {}, []
    for control in supplement.CONTROLS:
        name = f'q235-prover-book-128-{control}'
        report = results / name
        if not (report / 'historical.csv').is_file():
            continue
        folder = private / name
        method = supplement.method_for(control)
        path = folder / 'runs' / f'prefill-prover_book-01-{method}'
        record = export.read_run(path / 'done.json')
        row = record[0]
        supplement.verify_service(path, row, concurrency=128)
        supplement.verify_control(path, control, row)
        segments = {r['domain']: r for r in load(report / 'segments.csv')}
        pb.check(float(segments['full']['requests_per_s']) == row['requests_per_s'] and
                 all(int(segments[d]['matching_requests']) == hi-lo for d, (lo, hi) in BOUNDS.items()),
                 'Incomplete or inconsistent exported control')
        records[control] = record, pb.timings(path, row)
        published[control] = segments
        kv = load(report / 'kv.csv')[0] if (report / 'kv.csv').exists() else {}
        for domain, r in segments.items():
            summaries.append(dict(control=control, code_sha=row['code_sha'], domain=domain,
                                  requests=r['requests'], matching_identity=r['matching_requests'],
                                  **{k: r[k] for k in METRICS}, commits=row['commits'],
                                  committed_pairs=row['committed_pairs'], eplb_updates=row['eplb_updates'],
                                  kv_pool_tokens_per_rank=kv.get('min_kv_pool_tokens', '')))
    pb.check(summaries, 'No validated supplemental controls')
    pairs = []
    for baseline, method in PAIRS:
        if baseline not in records or method not in records:
            continue
        old, old_times = records[baseline]
        new, new_times = records[method]
        pb.check(old[0]['code_sha'] == new[0]['code_sha'], 'Direct timing pair uses different revisions')
        if (baseline, method) == ('padded', 'raw'):
            old_config = supplement.run.read(private / 'q235-prover-book-128-padded/supplement.json')
            new_config = supplement.run.read(private / 'q235-prover-book-128-raw/supplement.json')
            pb.check(old_config['patch_sha256'] == new_config['patch_sha256'], 'Planner control patch differs')
        matched = supplement.variant.output_agreement(new, old, new_times, old_times)
        pb.check(matched == 8192, 'Direct timing pair has different outputs')
        for domain, (lo, hi) in BOUNDS.items():
            r = dict(baseline=baseline, control=method, domain=domain, requests=hi-lo,
                     matching_outputs=sum(a == b for a, b in zip(old[1][lo:hi], new[1][lo:hi])))
            for metric in METRICS:
                a = float(published[baseline][domain][metric])
                b = float(published[method][domain][metric])
                r.update({f'baseline_{metric}': a, f'control_{metric}': b,
                          f'change_pct_{metric}': 100*(b/a-1)})
            pairs.append(r)
    out.mkdir(parents=True, exist_ok=False)
    pb.save(out / 'summary.csv', list(summaries[0]), summaries)
    if pairs:
        pb.save(out / 'pairs.csv', list(pairs[0]), pairs)
    missing = [c for c in supplement.CONTROLS if c not in records]
    (out / 'provenance.md').write_text(
        '# C128 supplemental dual-domain control summary\n\n'
        'Each accepted arm uses the frozen 8192-request Prover/BookCorpus stream. '
        'Direct pairs verify the same measured revision, ordered inputs and actual per-request outputs. '
        'Original four-method controls are historical references in each arm, recorded in historical.csv. '
        'Raw/padded uses the same patched runtime and only the planner metric differs. '
        'Distinct redundancy settings change the physical expert capacity and KV pool. '
        'Full stream is the primary throughput measure; domain and first/remaining cohorts are also retained. '
        'Single completed arm per control; run-to-run variance has not been estimated.\n\n'
        f'Accepted: {", ".join(records)}.\n\n'
        f'Without an accepted archive: {", ".join(missing) or "none"}. '
        'See COMMUNICATION.md for any failures or unfinished arms.\n')
    return len(records), len(pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('private', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print('Accepted controls and direct pair domain rows:', *summarize(args.private, args.results, args.out))
