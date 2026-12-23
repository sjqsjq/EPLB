"""Audit actual V3 formal batch records around the 24 static output differences."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re

from model_flash_native_concurrency import prefill_evidence
from model_formal_arm_report import write_csv
import engine
import run


def report(root,out):
    private=(root/'private').resolve();paths={'identity':private/'v3-fixed-cohort-06/prover-identity',
        'repeat':private/'v3-fixed-cohort-06/prover-repeat','static':private/'v3-static-fit-no-replica-01/static'}
    raw={k:[json.loads(line) for line in (p/'requests.jsonl').open()] for k,p in paths.items()}
    if any(len(v)!=4096 for v in raw.values()):raise ValueError('Incomplete actual formal records')
    differences=[i for i,(a,b,c) in enumerate(zip(raw['identity'],raw['repeat'],raw['static'])) if a['output_sha256']==b['output_sha256']!=c['output_sha256']]
    if len(differences)!=24:raise ValueError('Actual static mismatch count differs')
    files=[];ranks=[];positions=[]
    for label,path in paths.items():
        lines=(path/'server.log').read_text(errors='replace').splitlines();args=next(l for l in lines if 'server_args=ServerArgs(' in l)
        summaries=run.read(path/'summary.json');start=summaries['start_unix_ns']/1e9
        membership_pattern=r'(?i)\b(batch_rids|request_ids|input_sha256|request_id|req_pool_indices|rids)\s*[:=]'
        prefills=[]
        for line in lines:
            rank=engine._RANK.search(line);stamp=re.match(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})',line)
            if rank and stamp and (m:=re.search(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+)',line)):
                t=dt.datetime.strptime(stamp[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc).timestamp()-start
                prefills.append((int(rank[1]),t,int(m[1]),int(m[2])))
        membership_lines=sum(bool(re.search(membership_pattern,l)) for l in lines)
        files.append(dict(arm=label,actual_log_requests_enabled='log_requests=True' in args,actual_prefill_log_lines=len(prefills),
            actual_explicit_membership_lines=membership_lines,actual_request_rank_membership='unknown',actual_request_chunk_membership='unknown',
            actual_local_chunk_tokens=int(re.search(r'\bchunked_prefill_size=(\d+)',args)[1]),actual_dp_size=int(re.search(r'\bdp_size=(\d+)',args)[1])))
        ranks.extend(prefill_evidence(path,label))
        for i in differences:
            r=raw[label][i];lo=r['start_s'];hi=r['end_s']
            for rank in range(8):
                possible=[v for v in prefills if v[0]==rank and v[1]<=hi and v[1]+1>=lo]
                positions.append(dict(index=i,arm=label,rank=rank,request_start_s=lo,request_end_s=hi,
                    overlapping_logged_prefill_steps=len(possible),overlapping_logged_new_sequences=sum(v[2] for v in possible),
                    overlapping_logged_new_tokens=sum(v[3] for v in possible),actual_membership='unknown'))
    out.mkdir(parents=True,exist_ok=False);write_csv(out/'record-availability.csv',files);write_csv(out/'prefill-ranks.csv',ranks);write_csv(out/'mismatch-time-overlap.csv',positions)
    (out/'provenance.md').write_text('Actual full server and client logs for native identity, native repeat and frozen static V3. '
        'The logs record per-rank aggregate prefill step sizes and one-second timestamps, but request logging is disabled and '
        'no actual per-request rank/batch membership is present. The 24 differing request intervals are matched only to overlapping '
        'logged time windows per rank; those windows do not establish membership or chunk assignment. No rank is inferred from client concurrency, '
        'and all requested precise full-card memberships are marked unknown. Raw request text and hashes are excluded.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();report(a.root,a.out)
