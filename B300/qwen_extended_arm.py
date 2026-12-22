"""Publish one verified completed arm of the frozen two-domain extension."""
import argparse
import math
from pathlib import Path
import statistics

if __package__:
    from . import export, qwen_prover_book_capacity as capacity, qwen_prover_book_report as pb, qwen_gpu_telemetry as telemetry
else:
    import export, qwen_prover_book_capacity as capacity, qwen_prover_book_report as pb, qwen_gpu_telemetry as telemetry


def report(folder, out, method, concurrency, *, identity_folder=None, early_cohorts=False, verify=pb.verify_service):
    path = folder / 'runs' / f'prefill-prover_book-01-{method}'
    identity_path = (identity_folder or folder) / 'runs' / 'prefill-prover_book-01-identity'
    result = export.read_run(path / 'done.json')
    row = result[0]
    pb.check(row['method'] == method, 'Method and directory disagree')
    verify(path, row, concurrency=concurrency)
    events = pb.timings(path, row)
    identity = export.read_run(identity_path / 'done.json')
    verify(identity_path, identity[0], concurrency=concurrency)
    ref_events = pb.timings(identity_path, identity[0])
    pb.check(all(a[3] == b[3] for a, b in zip(events, ref_events)), 'Input order disagrees with Identity')
    cross_revision = row["code_sha"] != identity[0]["code_sha"]
    if cross_revision:
        pb.check(all(row[k] == identity[0][k] for k in export.GROUP if k != "code_sha"),
                 "Reference conditions differ across revisions")
        comparison = {"matching_requests": sum(a==b for a,b in zip(result[1],identity[1]))}
    else:
        comparison = export.compare(result, identity)
    segments = []
    domains=[('full',0,8192), ('prover',0,4096), ('book',4096,8192)]
    if early_cohorts:
        domains.extend((('prover_first768',0,768),('prover_remaining3328',768,4096),
                        ('book_first768',4096,4864),('book_remaining3328',4864,8192)))
    for domain,start,end in domains:
        cohort=events[start:end]
        values=sorted(r[2] for r in cohort)
        duration=row['duration_s'] if domain == 'full' else max(r[1] for r in cohort)-min(r[0] for r in cohort)
        segments.append(dict(method=method,domain=domain,requests=len(values),duration_s=duration,
            requests_per_s=len(values)/duration,mean_ttft_ms=statistics.mean(values),
            **{f'p{p}_ttft_ms':values[math.ceil(p*len(values)/100)-1] for p in (50,90,95,99)},
            matching_requests=sum(a==b for a,b in zip(result[1][start:end],identity[1][start:end]))))
    kv, ranks, error = None, [], None
    try:
        kv,ranks=capacity.read_arm(path,method,concurrency=concurrency,verify=verify)
    except ValueError as exc:
        error=str(exc)
    metadata=pb.run.read(path/'summary.json')
    gpu_samples=(telemetry.summarize(folder.parent/'gpu_samples.jsonl',metadata['start_unix_ns'],metadata['end_unix_ns'])
                 if metadata.get('start_unix_ns') and metadata.get('end_unix_ns') else [])
    windows=list(dict(zip(export.WINDOW_FIELDS,w)) for w in export.window_rows(path,row))
    trace=pb.timeline(path,events,row) if row['commits'] else []
    out.mkdir(parents=True,exist_ok=False)
    pb.save(out/'summary.csv',export.SUMMARY+('drain_gap_ms',),[row])
    pb.save(out/'segments.csv',list(segments[0]),segments)
    if method!='identity' and not cross_revision:
        pb.save(out/'pairs.csv',export.PAIRS,[comparison])
    if windows:
        pb.save(out/'windows.csv',export.WINDOW_FIELDS,windows)
    if trace:
        pb.save(out/'events.csv',list(trace[0]),trace)
    if gpu_samples:
        pb.save(out/'telemetry.csv',list(gpu_samples[0]),gpu_samples)
    if kv:
        pb.save(out/'kv.csv',list(kv),[kv])
        pb.save(out/'kv_ranks.csv',list(ranks[0]),ranks)
    (out/'provenance.md').write_text('\n'.join([
        f'# Qwen dual-domain C{concurrency} · {method}', '',
        'One completed arm, independent process. Paired group remains in progress until all four arms are validated.',
        f'Model revision `{row["model_revision"]}`; measured code `{row["code_sha"]}`; frozen input `{row["workload_sha256"]}`.',
        f'EP8, 8192 requests, {row["input_len"]} input / 1 output token, fully drained Prover→BookCorpus boundary; matching input order.',
        f'Exact single-token agreement against Identity: {comparison["matching_requests"]}/8192.',
        f'Identity reference revision `{identity[0]["code_sha"]}`.',
        'Cross-revision agreement is a correctness check; the timed variant pair uses the same patched code.' if cross_revision else 'Matched deployment and measured revision.',
        f'{row["requests_per_s"]:.6f} req/s, {row["commits"]} AERO commits, {row["committed_pairs"]} committed pairs, {row["eplb_updates"]} EPLB updates.',
        'Full throughput uses original duration; domain throughput uses first send to final completion. P50/P90/P95/P99 use nearest rank.',
        'The first 768/remaining 3328 cohorts are disjoint by send order, but their timing spans may overlap.' if early_cohorts else '',
        'Capacity data are from logged KV allocation and sampled queue metrics; staging cap and logged weight load memory are distinct from measured staging high water and parameter bytes.',
        f'KV audit: {error or "passed"}. Raw logs and request records remain local.',
        f'GPU monitor: {gpu_samples[0]["samples"]} interval-aligned NVML samples per rank. Sampled utilization and memory are not continuous high-water or saturation evidence.' if gpu_samples else 'No interval-aligned GPU utilization samples available for this arm.',
        'Output mismatches, if present, are retained as diagnostic evidence and invalidate performance claims for that pair.', '',
    ]))
    return row,comparison,kv,error


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--method',choices=pb.METHODS,required=True)
    p.add_argument('--concurrency',type=int,required=True)
    p.add_argument('--identity-folder',type=Path)
    a=p.parse_args()
    row,pair,kv,error=report(a.folder,a.out,a.method,a.concurrency,identity_folder=a.identity_folder)
    print(row['method'],row['requests_per_s'],pair['matching_requests'],row['commits'],row['committed_pairs'],
          'KV',kv['min_kv_pool_tokens'] if kv else error)
