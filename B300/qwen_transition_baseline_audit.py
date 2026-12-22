"""Verify historical static profile provenance and native EPLB update timing."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from qwen_prover_book_report import check, engine, export, run, save, timings, verify_service


def similarity(profile,counts):
    denom=np.linalg.norm(profile,axis=1)*np.linalg.norm(counts,axis=1)
    check(bool((denom>0).all()),'Empty routed layer')
    cosine=np.sum(profile*counts,axis=1)/denom
    overlap=[len(set(np.argsort(a)[-8:])&set(np.argsort(b)[-8:])) for a,b in zip(profile,counts)]
    return float(cosine.mean()),float(np.median(cosine)),float(np.mean(overlap))


def profile_audit(private,repo):
    path=repo/'B300/profiles/logical_count_235b.json';raw=path.read_bytes()
    profile=np.array(json.loads(raw)['logical_count'],dtype=np.float64)
    historic=json.loads(subprocess.check_output(['git','-C',str(repo),'show','d65507d:OEPLB/repro/counts235b.json']))
    check(profile.shape==(94,128) and np.array_equal(profile,np.array(historic['counts'])),'Historical profile content differs')
    capture=private/'q235-near-capture-01'; groups={}
    with (capture/'screen.csv').open() as fp:
        for row in csv.DictReader(fp):
            if row['threshold']!='0':continue
            setting=(int(row['length']),int(row['concurrency']))
            with np.load(capture/'windows'/f'{int(row["window"]):04d}.npz',allow_pickle=False) as data:
                counts=data['raw'].copy();mapping=data['mapping']
            check(counts.shape==profile.shape and np.all(mapping==np.arange(128)), 'Not an Identity logical route capture')
            groups.setdefault(setting,[]).append(counts)
    check(sum(map(len,groups.values()))==78,'Expected existing short Prover capture windows')
    rows=[]
    for (length,c),values in sorted(groups.items()):
        mean,median,overlap=similarity(profile,np.sum(values,axis=0))
        rows.append(dict(scope='short_Prover_proxy',input_len=length,concurrency=c,available_windows=len(values),mean_layer_cosine=mean,median_layer_cosine=median,mean_layer_top8_overlap=overlap))
    counts=np.load(private/'q235-calibration-01/profile.npy',allow_pickle=False)
    mean,median,overlap=similarity(profile,counts)
    rows.append(dict(scope='independent_source_code_calibration',input_len=None,concurrency=None,available_windows=8,mean_layer_cosine=mean,median_layer_cosine=median,mean_layer_top8_overlap=overlap))
    return hashlib.sha256(raw).hexdigest(),rows


def dynamic_audit(private,concurrency,profile_sha):
    folder=private/f'q235-prover-book-{concurrency}-post-kv-baselines'
    manifest=run.read(folder/'manifest.json');check(manifest['config']['profile_sha256']==profile_sha,'Profile hash differs')
    static=folder/'runs/prefill-prover_book-01-static';s=export.read_run(static/'done.json')[0];verify_service(static,s,concurrency=concurrency)
    path=folder/'runs/prefill-prover_book-01-eplb';r=export.read_run(path/'done.json')[0];verify_service(path,r,concurrency=concurrency)
    events=timings(path,r);origin=run.read(path/'summary.json')['start_unix_ns']/1e9;book=events[4096][0]
    byrank={i:dict(start=[],end=[]) for i in range(8)}
    for line in (path/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        if not rank:continue
        m=re.search(r'\[EPLBManager\] rebalance (start|end)(?: time=([\d.]+)s)?',line)
        if not m:continue
        stamp=datetime.strptime(line[1:20],'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()-origin
        byrank[int(rank[1])][m[1]].append((stamp,float(m[2]) if m[2] else None))
    check(all(len(v['start'])==len(v['end'])==r['eplb_updates'] for v in byrank.values()),'Incomplete native rank update evidence')
    rows=[]
    for i in range(r['eplb_updates']):
        starts=[v['start'][i][0] for v in byrank.values()];ends=[v['end'][i][0] for v in byrank.values()]
        durations=[v['end'][i][1] for v in byrank.values()]
        check(all(a<=b for a,b in zip(starts,ends)) and all(d is not None and d>=0 for d in durations),'Native update time evidence invalid')
        lo=max(ends);hi=lo+1
        rows.append(dict(concurrency=concurrency,update_index=i+1,start_client_lower_s=min(starts),all_rank_end_client_lower_s=lo,all_rank_end_client_upper_s=hi,
                         end_rel_book_lower_s=lo-book,end_rel_book_upper_s=hi-book,
                         phase='Prover' if hi<=book else 'Book' if lo>=book else 'boundary_unknown',
                         sent_at_full_end_low=sum(e[0]<lo for e in events),sent_at_full_end_high=sum(e[0]<hi for e in events),
                         completed_at_full_end_low=sum(e[1]<lo for e in events),completed_at_full_end_high=sum(e[1]<hi for e in events),
                         book_sent_low=sum(e[0]<lo for e in events[4096:]),book_sent_high=sum(e[0]<hi for e in events[4096:]),
                         book_completed_low=sum(e[1]<lo for e in events[4096:]),book_completed_high=sum(e[1]<hi for e in events[4096:]),
                         min_rank_reported_host_s=min(durations),max_rank_reported_host_s=max(durations)))
    return rows


def aero_audit(private,concurrency):
    rows=[]
    for arm in ('control','8'):
        folder=private/f'q235-prover-book-{concurrency}-ipc-round-late-prepare-{arm}'
        path=folder/'runs/prefill-prover_book-01-aero';row=export.read_run(path/'done.json')[0]
        verify_service(path,row,concurrency=concurrency);events=timings(path,row)
        from qwen_prover_book_report import timeline
        timeline_commits=[r for r in timeline(path,events,row) if r['event']=='commit']
        origin=run.read(path/'summary.json')['start_unix_ns']/1e9;book=events[4096][0]
        ranks={i:[] for i in range(8)}
        for line in (path/'server.log').open(errors='replace'):
            rank=engine._RANK.search(line);m=engine._COMMIT.search(line)
            if not rank or not m:continue
            stamp=datetime.strptime(line[1:20],'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()-origin
            ranks[int(rank[1])].append((stamp,int(m[1])))
        check(all(len(r)==row['commits'] for r in ranks.values()),'Incomplete rank AERO commits')
        for i,commit in enumerate(timeline_commits):
            check(all(r[i][1]==commit['pairs'] for r in ranks.values()),'Rank migration pair mismatch')
            lo=max(r[i][0] for r in ranks.values());hi=lo+1
            rows.append(dict(concurrency=concurrency,arm=arm,commit_index=i+1,window=commit['window'],pairs=commit['pairs'],
                             all_rank_end_client_lower_s=lo,all_rank_end_client_upper_s=hi,
                             end_rel_book_lower_s=lo-book,end_rel_book_upper_s=hi-book,
                             phase='Prover' if hi<=book else 'Book' if lo>=book else 'boundary_unknown',
                             book_sent_low=sum(e[0]<lo for e in events[4096:]),book_sent_high=sum(e[0]<hi for e in events[4096:]),
                             book_completed_low=sum(e[1]<lo for e in events[4096:]),book_completed_high=sum(e[1]<hi for e in events[4096:])))
    return rows


def report(private,repo,out,concurrency):
    digest,similarities=profile_audit(private,repo);rows=[];aero=[]
    for c in concurrency:
        rows.extend(dynamic_audit(private,c,digest));aero.extend(aero_audit(private,c))
    out.mkdir(parents=True,exist_ok=False);save(out/'profile_similarity.csv',list(similarities[0]),similarities);save(out/'eplb_updates.csv',list(rows[0]),rows);save(out/'aero_updates.csv',list(aero[0]),aero)
    (out/'provenance.md').write_text('Historical static profile SHA256 '+digest+' has exactly all 94×128 count values from B300 ancestor d65507d OEPLB/repro/counts235b.json. The historical recorder archive identifies model and count geometry but does not establish the source request corpus or its disjointness from the frozen Prover/Book input. No current Book per-expert route histogram is retained; six short-Prover Identity capture settings are proxy comparisons with 128/256 input lengths, and independent source-code calibration is another proxy, not the 1024-token dual-domain workload. Layer-normalized cosine and top-eight overlap are aggregate CPU descriptions; no causal routing match is inferred. Native EPLB rank logs are aligned with actual client wall start and Book first send. Every rank must log matching native rebalance starts/ends; host duration is emitted by the actual runtime after update_expert_location and device synchronization. All-rank completion bounds use the latest rank end timestamp and one-second log resolution; request sent/completed bounds distinguish them. This observes completed rebalances, not the exact number of moved expert weights or a per-layer mapping digest, which were not logged. The same all-rank completion timestamp bounds are exported for actual AERO commits, including their actual exchange pair counts. No new GPU experiment.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('repo',type=Path);p.add_argument('out',type=Path);p.add_argument('--concurrency',type=int,nargs='+',required=True);a=p.parse_args();report(a.private,a.repo,a.out,a.concurrency)
