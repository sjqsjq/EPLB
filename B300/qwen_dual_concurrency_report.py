"""Summarize accepted complete drained-stream concurrency groups, preserving revision boundaries."""
import argparse
import csv
from pathlib import Path
import statistics


def reads(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def report(root,out):
    names={64:'q235-prover-book-64',128:'q235-prover-book-01',256:'q235-prover-book-256',512:'q235-prover-book-512-retry-02'}
    methods=('identity','aero','static','eplb');rows=[];pairs=[]
    for concurrency,name in names.items():
        path=root/name
        summary={r['method']:r for r in reads(path/'summary.csv')}
        compared=reads(path/'pairs.csv')
        if set(summary)!=set(methods) or len(compared)!=6 or any(int(r['matching_requests'])!=8192 for r in compared):
            raise ValueError(f'Incomplete accepted four-arm pair: {name}')
        tail={(r['method'],r['domain']):r for r in reads(root/(name+'-tail')/'summary.csv')}
        kv={r['method']:r for r in reads(root/(name+'-kv')/'summary.csv')}
        for method in methods:
            current=summary[method]; full=tail[method,'full'];capacity=kv[method]
            if int(current['concurrency'])!=concurrency or current['workload_sha256']!='0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40':
                raise ValueError('Unexpected frozen input or concurrency')
            record=dict(concurrency=concurrency,method=method,session=name,code_sha=current['code_sha'],
                 requests_per_s=current['requests_per_s'],
                 **{name:full[name] for name in ('mean_ttft_ms','p50_ttft_ms','p90_ttft_ms','p95_ttft_ms','p99_ttft_ms')},
                 **{name:current[name] for name in ('commits','committed_pairs','eplb_updates','host_ms')},
                 **{name:capacity[name] for name in ('client_peak_inflight','client_mean_inflight','min_kv_pool_tokens',
                                                     'max_logged_per_rank_queue','max_logged_kv_usage')})
            telemetry=root/(name+'-'+method)/'telemetry.csv'
            sample=reads(telemetry) if telemetry.is_file() else []
            record.update(gpu_samples=sample[0]['samples'] if sample else '',
                 gpu_mean_sample_util_pct=statistics.mean(float(r['gpu_utilization_mean_pct']) for r in sample) if sample else '',
                 gpu_peak_sample_memory_mib=max(float(r['gpu_memory_peak_sample_mib']) for r in sample) if sample else '')
            rows.append(record)
        for control in ('identity','static','eplb'):
            aero=tail['aero','full'];base=tail[control,'full'];rate=float(summary['aero']['requests_per_s']);base_rate=float(summary[control]['requests_per_s'])
            pairs.append(dict(concurrency=concurrency,session=name,baseline=control,matching_requests=8192,
                throughput_change_pct=100*(rate/base_rate-1),
                **{f'{metric}_change_pct':100*(float(aero[metric])/float(base[metric])-1)
                   for metric in ('mean_ttft_ms','p50_ttft_ms','p90_ttft_ms','p95_ttft_ms','p99_ttft_ms')}))
    out.mkdir(parents=True,exist_ok=False)
    for name,records in (('summary',rows),('pairs',pairs)):
        with (out/(name+'.csv')).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    (out/'provenance.md').write_text('''# Same dual-domain workload across concurrency levels

C64/128/256/512, each accepted independently restarted four-arm block, six pairs each with 8192/8192 exact single-token outputs. Same frozen ordered Prover→BookCorpus inputs, EP8, 1024/1 and fully drained domain boundary. Original C512 partial run (including failed static arm) is retained separately; the accepted C512 block reruns all methods using the repaired client connection pool at the phase boundary, with one continuous server and timing clock. Compare methods within each concurrency; differing execution dates, client revisions, and missing earlier telemetry are explicit in the rows and underlying manifests. The four levels are separate blocks with no replicate uncertainty estimate. Sampled NVML data and logged KV/queues cannot establish continuous utilization or absolute saturation. All measured positive and negative throughput and latency changes retained.
''')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();report(a.results,a.out)
