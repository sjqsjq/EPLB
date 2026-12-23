"""Build a static EPLB profile from disjoint real native calibration in both domains."""
import argparse
import os
from pathlib import Path

import client
import run


def prepare(root, mid):
    private = (root / 'private').resolve()
    calibration = private / f'{mid}-independent-calibration-01'
    dual = private / f'{mid}-dual-formal-input-02/prover_book-8192-1024-1.jsonl'
    jobs, spec = client.prepare(dual)
    if (spec['scenario'], spec['count'], spec['input_len'], spec['output_len']) != ('prover_book',8192,1024,1):
        raise ValueError('Unexpected frozen dual workload')
    test_hashes = {job[0]['input_sha256'] for job in jobs}
    matrices, sources, used_hashes = [], [], set()
    for domain in ('prover','book'):
        profile = calibration / f'{domain}-profile.json'
        meta = run.read(profile.with_suffix('.metadata.json'))
        if not meta['disjoint_from_test'] or meta['profile_sha256'] != run.sha(profile):
            raise ValueError('Independent native profile provenance differs')
        captured, captured_spec = client.prepare(calibration / f'{domain}-512-1024-1.jsonl')
        hashes = {job[0]['input_sha256'] for job in captured}
        if (len(captured) != 512 or len(hashes) != 512 or hashes & test_hashes
                or hashes & used_hashes or captured_spec['workload_sha256'] != meta['calibration_workload_sha256']):
            raise ValueError('Calibration request identity or disjointness differs')
        used_hashes.update(hashes)
        matrix = run.read(profile)['logical_count']
        if not matrix or not matrix[0] or any(len(row) != len(matrix[0]) for row in matrix):
            raise ValueError('Invalid native profile dimensions')
        if any(type(value) is not int or value < 0 for row in matrix for value in row):
            raise ValueError('Invalid native expert route count')
        matrices.append(matrix)
        sources.append(dict(domain=domain, requests=len(captured), profile_sha256=meta['profile_sha256'],
                            trace_sha256=meta['trace_sha256'], model_revision=meta['model_revision'],
                            workload_sha256=captured_spec['workload_sha256'],
                            actual_native_forward_count=meta['actual_native_forward_count'],
                            actual_native_input_tokens=meta['actual_native_input_tokens'],
                            total_route_count=sum(map(sum,matrix))))
    first, second = matrices
    if (len(first),len(first[0])) != (len(second),len(second[0])) or sources[0]['model_revision'] != sources[1]['model_revision']:
        raise ValueError('Independent profile shape or model revision differs')
    pooled = [[a+b for a,b in zip(left,right)] for left,right in zip(first,second)]
    target = dual.parent / 'independent-pooled-profile.json'
    payload = dict(logical_count=pooled)
    if target.exists() and run.read(target) != payload:
        raise ValueError('Existing independent pooled profile differs')
    if not target.exists():
        run.write(target,payload)
    metadata = dict(model=mid, model_revision=sources[0]['model_revision'], profile_sha256=run.sha(target),
                    layers=len(pooled), experts=len(pooled[0]), source_profiles=sources,
                    disjoint_from_test=True, overlap_requests=0, unique_calibration_requests=len(used_hashes),
                    test_unique_requests=len(test_hashes), dual_workload_sha256=spec['workload_sha256'],
                    total_route_count=sum(map(sum,pooled)))
    run.write(target.with_suffix('.metadata.json'), metadata)
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    rows = [prepare(args.root, mid) for mid in ('v3','glm53','v41flash')]
    args.out.mkdir(parents=True, exist_ok=False)
    run.write(args.out/'profiles.json', dict(models=rows))
    (args.out/'provenance.md').write_text('CPU aggregation of separately captured native Prover and Book '
        'expert route counts from 512 independent requests in each domain. All full-input hashes are '
        'validated disjoint from the frozen real dual test and each other. The resulting profile is '
        'available for a conditional fresh static +16 EPLB control; no service run is claimed here.\n')
