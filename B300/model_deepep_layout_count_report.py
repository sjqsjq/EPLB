"""Independent per-forward/layer exact sender raw and receiver padded count audit."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
import torch

import client
import engine
from model_formal_arm_report import write_csv
import run


def report(root,out):
    private=(root/'private').resolve();folder=private/'v41flash-deepep-layout-count-01'
    groups=defaultdict(dict)
    for path in sorted((folder/'counts').glob('*.pt')):
        entry=torch.load(path,map_location='cpu',weights_only=True)
        key=entry['phase'],int(entry['forward']);rank=int(entry['rank'])
        if rank in groups[key]:raise ValueError('Duplicate actual capture rank')
        groups[key][rank]=entry['layers']
    rows=[];rank_rows=[];missing=[]
    for (phase,forward),group in sorted(groups.items()):
        if set(group)!=set(range(8)) or any(set(entry)!=set(range(40)) for entry in group.values()):
            missing.append(dict(phase=phase,forward=forward,actual_ranks=len(group),
                                layer_counts=' '.join(str(len(group.get(r,{}))) for r in range(8))))
            continue
        for layer in range(40):
            entries=[group[r][layer] for r in range(8)]
            old=[];layout=[];receiver=[]
            for rank,entry in enumerate(entries):
                raw=np.asarray(entry['aero_raw'],dtype=np.int64)
                send=np.asarray(entry['layout_raw'],dtype=np.int64)
                full=np.asarray(entry['dispatch_full_raw'],dtype=np.int64)
                recv=np.asarray(entry['receiver_aligned'],dtype=np.int64)
                if raw.shape!=(384,) or send.shape!=raw.shape or full.shape!=raw.shape or recv.shape!=(48,) or entry['alignment']!=128:
                    raise ValueError('Unexpected actual expert count layout or alignment')
                if min(raw.min(),send.min(),recv.min())<0:
                    raise ValueError('Negative expert count')
                old.append(raw);layout.append(send);receiver.append(recv)
                rank_rows.append(dict(phase=phase,forward=forward,layer=layer,rank=rank,actual_migrations=entry['actual_migrations'],
                      valid_rows=entry['actual_valid_rows'],dispatch_rows=entry['actual_dispatch_rows'],aero_raw_ids=int(raw.sum()),
                      layout_raw_ids=int(send.sum()),receiver_aligned_rows=int(recv.sum()),sender_mismatch_slots=int(np.count_nonzero(raw!=send)),
                      sender_abs_error=int(np.abs(raw-send).sum()),layout_vs_full_histogram_mismatch_slots=int(np.count_nonzero(send!=full))))
            raw=np.stack(old);send=np.stack(layout);recv=np.concatenate(receiver)
            global_raw=raw.sum(axis=0);global_send=send.sum(axis=0)
            padded=(global_raw+127)//128*128
            rows.append(dict(phase=phase,forward=forward,physical_layer=layer,actual_rank_count=8,
                  min_actual_migrations=min(e['actual_migrations'] for e in entries),max_actual_migrations=max(e['actual_migrations'] for e in entries),
                  valid_input_rows=sum(e['actual_valid_rows'] for e in entries),actual_dispatch_rows=sum(e['actual_dispatch_rows'] for e in entries),
                  actual_idle_ranks=sum(e['actual_valid_rows']==0 for e in entries),aero_raw_ids=int(global_raw.sum()),
                  layout_raw_ids=int(global_send.sum()),actual_receiver_aligned_rows=int(recv.sum()),aero_aligned_rows=int(padded.sum()),
                  local_sender_mismatch_slots=int(np.count_nonzero(raw!=send)),global_sender_mismatch_slots=int(np.count_nonzero(global_raw!=global_send)),
                  receiver_aligned_mismatch_slots=int(np.count_nonzero(padded!=recv)),receiver_aligned_abs_error=int(np.abs(padded-recv).sum())))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'forward-layer-evidence.csv',rows);write_csv(out/'rank-layer-evidence.csv',rank_rows);write_csv(out/'incomplete-forwards.csv',missing)
    audit=engine.audit(folder/'server.log','aero')
    initial={}
    for line in (folder/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        event=re.search(r'\[AERO-LOCAL073-COUNT-INITIAL\] identity=(True|False) shape=(\d+)x(\d+) sha=([a-f0-9]{64})',line)
        if rank and event:initial[int(rank[1])]=dict(rank=int(rank[1]),identity=event[1],layers=int(event[2]),experts=int(event[3]),map_sha256=event[4])
    write_csv(out/'initial-map-evidence.csv',list(initial.values()))
    ref=[json.loads(line) for line in (private/'v41flash-fixed-cohort-13/prover-identity/requests.jsonl').open()]
    agreement={}
    for phase in ('main','serial'):
        path=folder/f'{phase}-requests.json'
        if not path.is_file():continue
        records=run.read(path)
        if records and not any('error' in r for r in records):
            agreement[phase]=dict(actual_outputs=len(records),exact_to_native=round(len(records)*client.agreement(records,ref[:len(records)])))
    phases={}
    for phase in sorted({r['phase'] for r in rows}):
        subset=[r for r in rows if r['phase']==phase]
        phases[phase]=dict(actual_complete_forwards=len({r['forward'] for r in subset}),actual_layers=len(subset),
             max_idle_ranks=max(r['actual_idle_ranks'] for r in subset),sender_mismatch_slots=sum(r['local_sender_mismatch_slots'] for r in subset),
             global_raw_mismatch_slots=sum(r['global_sender_mismatch_slots'] for r in subset),
             padded_receiver_mismatch_slots=sum(r['receiver_aligned_mismatch_slots'] for r in subset))
    raw_mismatches=sum(r['local_sender_mismatch_slots'] for r in rows)
    pad_mismatches=sum(r['receiver_aligned_mismatch_slots'] for r in rows)
    layout_mismatches=sum(r['layout_vs_full_histogram_mismatch_slots'] for r in rank_rows)
    gate=bool(rows and not missing and not raw_mismatches and not pad_mismatches and not layout_mismatches and audit['commits']
              and all(name in phases for name in ('main-before','main-after','serial-after'))
              and phases['serial-after']['max_idle_ranks']>0 and len(initial)==8 and all(r['identity']=='True' for r in initial.values())
              and len({r['map_sha256'] for r in initial.values()})==1)
    run.write(out/'gate.json',dict(passed=gate,actual_complete_forward_layers=len(rows),actual_rank_layer_calls=len(rank_rows),
           actual_incomplete_forwards=len(missing),raw_sender_mismatch_slots=raw_mismatches,
           padded_receiver_mismatch_slots=pad_mismatches,layout_vs_full_histogram_mismatch_slots=layout_mismatches,
           phases=phases,actual_commits=audit['commits'],actual_pairs=audit['committed_pairs'],
           actual_route_samples=audit['sampled_forwards'],actual_requests=agreement))
    (out/'provenance.md').write_text('Actual native Flash13 diagnostic captures the original AERO per-layer raw histogram and '
         'DeepEP sender num_tokens_per_expert on the same sampled physical forward, plus the entire dispatch input histogram '
         'and each owner-aligned receiver list. Independent CPU sums all eight senders before rounding to the actual 128 row alignment, '
         'matching the fixed-alignment AERO padding operation. Idle senders, pre- and post-actual migrations and serial '
         'requests are checked separately. No raw route IDs or request hashes exported. Diagnostic event waits and CPU transfers '
         'are deliberately heavy; no service throughput is reported. Missing ranks/layers and any difference reject the replacement gate.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.root,a.out)
