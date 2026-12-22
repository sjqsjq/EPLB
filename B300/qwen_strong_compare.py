"""Compare C128 round, static +0 and dynamic +0 with identical runtime sources."""
import argparse
import csv
from pathlib import Path

if __package__:
    from . import qwen_dual_supplement as supplement, qwen_prefix_audit as prefix
else:
    import qwen_dual_supplement as supplement
    import qwen_prefix_audit as prefix

pb, export, run = supplement.pb, supplement.export, supplement.run
METRICS = ('requests_per_s','mean_ttft_ms','p50_ttft_ms','p90_ttft_ms','p95_ttft_ms','p99_ttft_ms')
DOMAINS = {'full':(0,8192),'prover':(0,4096),'book':(4096,8192)}


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def report(private,results,out,prefix_out):
    folders={'round':'q235-prover-book-128-ipc-round',
             'static0':'q235-prover-book-128-strong-static0','eplb0':'q235-prover-book-128-strong-eplb0'}
    methods={'round':'aero','static0':'static','eplb0':'eplb'}
    round_manifest=run.read(private/folders['round']/'manifest.json')
    round_info=run.read(private/folders['round']/'variant.json')
    records, segments, paths, summary = {}, {}, [], []
    for control,folder in folders.items():
        root=private/folder; method=methods[control]; path=root/'runs'/f'prefill-prover_book-01-{method}'
        paths.append(path)
        manifest=run.read(root/'manifest.json')
        pb.check(manifest['code_sha']==round_manifest['code_sha'] and manifest['config']==round_manifest['config'],
                 'Complete runtime or client source manifest differs')
        record=export.read_run(path/'done.json'); row=record[0]
        pb.verify_service(path,row,concurrency=128)
        if control!='round':
            info=run.read(root/'strong.json')
            pb.check(info['flags']==round_info['flags'] and info['patch_sha256']==round_info['patch_sha256'],
                     'Different isolation flags or patch')
            supplement.verify_control(path,control,row)
        records[control]=record,pb.timings(path,row)
        report_dir=results/folder
        segments[control]={r['domain']:r for r in load(report_dir/'segments.csv')}
        kv=load(report_dir/'kv.csv')[0]
        startup=load(report_dir/'startup.csv')
        pb.check(len(startup)==8 and all(r['prebuild_reserved_bytes']=='0' for r in startup),'Unexpected prebuild')
        for domain,r in segments[control].items():
            summary.append(dict(control=control,domain=domain,requests=r['requests'],
                                **{k:r[k] for k in METRICS},matching_identity=r['matching_requests'],
                                commits=row['commits'],committed_pairs=row['committed_pairs'],eplb_updates=row['eplb_updates'],
                                kv_pool_tokens_per_rank=kv['min_kv_pool_tokens'],start_to_measuring_s=startup[0]['start_to_measuring_s']))
    pairs=[]
    for baseline,control in (('static0','round'),('eplb0','round'),('static0','eplb0')):
        old,old_times=records[baseline];new,new_times=records[control]
        pb.check(supplement.variant.output_agreement(new,old,new_times,old_times)==8192,'Direct output mismatch')
        pb.check(export.compare(new,old)['matching_requests']==8192,'Direct conditions differ')
        for domain,(lo,hi) in DOMAINS.items():
            r=dict(baseline=baseline,control=control,domain=domain,requests=hi-lo,
                   matching_outputs=sum(a==b for a,b in zip(old[1][lo:hi],new[1][lo:hi])))
            for metric in METRICS:
                a=float(segments[baseline][domain][metric]);b=float(segments[control][domain][metric])
                r.update({f'baseline_{metric}':a,f'control_{metric}':b,f'change_pct_{metric}':100*(b/a-1)})
            pairs.append(r)
    prefix.analyze([private/'q235-prover-book-01/runs/prefill-prover_book-01-identity',*paths],prefix_out)
    out.mkdir(parents=True,exist_ok=False)
    pb.save(out/'summary.csv',list(summary[0]),summary)
    pb.save(out/'pairs.csv',list(pairs[0]),pairs)
    (out/'provenance.md').write_text(
        '# C128 same-runtime zero-replica strong controls\n\n'
        f'All three actual manifests have exactly equal deployment and source hashes, revision `{round_manifest["code_sha"]}`. '
        'The previously accepted round AERO arm is reused. Two new native +0 arms reproduce its pinned runtime, '
        'revised client and frozen input order. Every pair matches all outputs. Cache is lazy geometric with no '
        'prebuild. Native arms have no active AERO controller. Startup interval and KV capacity are actually logged. '
        'Full stream and two domain comparisons are primary; first/remaining cohorts and five prefix cuts are '
        'retained. These are single independent arms, with no estimate of between-run variance.\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('private',type=Path);parser.add_argument('results',type=Path)
    parser.add_argument('out',type=Path);parser.add_argument('prefix_out',type=Path)
    args=parser.parse_args();report(args.private,args.results,args.out,args.prefix_out)
