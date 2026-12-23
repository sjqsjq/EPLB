"""Freeze drained 4096 Prover -> 4096 Book inputs from exact prior single-domain streams."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import client
import run
import workload


def prepare(root, mid):
    private = (root / 'private').resolve()
    original = private / f'{mid}-fixed-formal-input-01'
    target = private / f'{mid}-dual-formal-input-02'
    target.mkdir(exist_ok=True)
    output = target / 'prover_book-8192-1024-1.jsonl'
    checksum = output.with_suffix('.sha256')
    inputs = [original / f'{domain}-4096-1024-1.jsonl' for domain in ('prover', 'book')]
    metadata, ordered = [], []
    for domain, path in zip(('prover', 'book'), inputs):
        digest = run.sha(path)
        if path.with_suffix('.sha256').read_text().strip() != digest:
            raise ValueError('Prior frozen single-domain input changed')
        jobs, spec = client.prepare(path)
        if (spec['scenario'], spec['count'], spec['input_len'], spec['output_len']) != (domain,4096,1024,1):
            raise ValueError('Incorrect actual frozen single-domain input')
        metadata.append(dict(domain=domain, count=len(jobs), input_file_sha256=digest,
                             source_workload_sha256=spec['workload_sha256']))
        ordered.extend((domain, row['input_sha256']) for row, _ in jobs)

    if not output.exists():
        if checksum.exists():
            raise FileExistsError('Incomplete previous dual freeze')
        with tempfile.TemporaryDirectory(dir=target) as temp:
            draft = Path(temp) / output.name
            with draft.open('wb') as fp:
                index = 0
                for phase, path in enumerate(inputs):
                    for line in path.open():
                        row = json.loads(line)
                        row.update(index=index, phase=phase, count=8192, scenario='prover_book')
                        fp.write(workload.encode(row) + b'\n')
                        index += 1
            jobs, spec = client.prepare(draft)
            if [(r['domain'],r['input_sha256']) for r,_ in jobs] != ordered:
                raise ValueError('Dual freeze changed actual input order')
            draft.rename(output)
        checksum.write_text(run.sha(output))
    jobs, spec = client.prepare(output)
    if (not checksum.exists() or checksum.read_text().strip() != run.sha(output)
        or [(r['domain'],r['input_sha256']) for r,_ in jobs] != ordered):
        raise ValueError('Frozen dual stream differs')
    return dict(model=mid, scenario='prover_book', domain_counts=[4096,4096],
                input_len=1024, output_len=1, sources=metadata,
                dual_workload_sha256=spec['workload_sha256'], dual_file_sha256=run.sha(output),
                exact_ordered_single_domain_inputs=True, drained_client_phases=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    results = [prepare(args.root, mid) for mid in ('v41flash','v3','glm53')]
    args.out.mkdir(parents=True, exist_ok=False)
    run.write(args.out / 'workloads.json', dict(models=results))
    (args.out / 'provenance.md').write_text(
        'CPU-only freeze of the exact existing 4096 Prover and 4096 Book inputs per model, '
        'with unchanged token IDs and full-input digests. Their ordered concatenation is '
        'validated through client.prepare for the prover_book scenario, which drains '
        'the first phase and keeps the same service process and client clock. This records '
        'a proposed reproducible dual-domain workload only; no service run or migration '
        'has been performed for these frozen streams.\n')
