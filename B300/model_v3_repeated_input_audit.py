"""Audit true repeated input identity and freeze ten targeted diagnostic cohorts with unchanged neighbors."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from model_formal_arm_report import write_csv
from model_v3_static_output_overlap import SOURCES
import run


def analyze(root,out):
    private=(root/'private').resolve();sources=dict(SOURCES,rank_local='v3-static-rank-local-01/static')
    data={key:[json.loads(line) for line in (private/source/'requests.jsonl').open()] for key,source in sources.items()};base=data['native']
    if any(len(v)!=4096 or any((a['index'],a['input_sha256'],a['output_tokens'])!=(b['index'],b['input_sha256'],b['output_tokens']) for a,b in zip(base,v)) for v in data.values()):raise ValueError('Actual input identity differs')
    groups=defaultdict(list)
    for i,r in enumerate(base):groups[r['input_sha256']].append(i)
    affected=[g for g in groups.values() if any(data['static'][i]['output_sha256']!=base[i]['output_sha256'] for i in g)]
    if len(affected)!=10:raise ValueError('Actual target group count differs')
    summary=[];detail=[];targets=[];affected_hash={base[g[0]]['input_sha256'] for g in affected}
    for name,rows in data.items():
        inconsistent=[g for g in groups.values() if len({rows[i]['output_sha256'] for i in g})>1]
        summary.append(dict(arm=name,actual_requests=len(rows),unique_input_hash_count=len(groups),actual_repeated_input_groups=sum(len(g)>1 for g in groups.values()),
            actual_same_input_inconsistent_output_groups=len(inconsistent),actual_positions_in_inconsistent_groups=sum(map(len,inconsistent)),
            actual_differences_vs_identity=sum(a['output_sha256']!=b['output_sha256'] for a,b in zip(base,rows)),
            actual_period1625_equal=sum(rows[i]['input_sha256']==rows[i+1625]['input_sha256'] for i in range(4096-1625)),actual_period1625_pairs=4096-1625))
    for ordinal,g in enumerate(affected):
        target=next(i for i in g if data['static'][i]['output_sha256']!=base[i]['output_sha256'])
        candidates=sorted(range(len(base)),key=lambda i:(abs(i-target),i));neighbors=[];used={base[target]['input_sha256']}
        for i in candidates:
            key=base[i]['input_sha256']
            if key in used or key in affected_hash or any(v[i]['output_sha256']!=base[i]['output_sha256'] for v in data.values()):continue
            neighbors.append(i);used.add(key)
            if len(neighbors)==7:break
        if len(neighbors)!=7:raise ValueError('No seven unchanged distinct neighbors')
        targets.append(dict(group=ordinal,target_index=target,indices=sorted([target]+neighbors),pinned_rank=ordinal%8))
        for name,rows in data.items():
            alternatives=[i for i in g if rows[i]['output_sha256']!=base[i]['output_sha256']]
            detail.append(dict(group=ordinal,representative_index=target,actual_occurrences=len(g),occurrence_indices=' '.join(map(str,g)),arm=name,
                actual_different_occurrences=len(alternatives),actual_distinct_outputs=len({rows[i]['output_sha256'] for i in g}),
                same_static_alternate_occurrences=sum(rows[i]['output_sha256']==data['static'][i]['output_sha256'] for i in alternatives)))
    probe_hashes=set()
    for name in ('probes_before.jsonl','probes_after.jsonl'):
        for line in (private/SOURCES['native']/name).open():
            r=json.loads(line)
            if 'input_sha256' in r:probe_hashes.add(r['input_sha256'])
    out.mkdir(parents=True,exist_ok=False);write_csv(out/'summary.csv',summary);write_csv(out/'affected-groups.csv',detail)
    write_csv(out/'target-cohorts.csv',[dict(group=t['group'],target_index=t['target_index'],actual_pinned_rank=t['pinned_rank'],selected_indices=' '.join(map(str,t['indices']))) for t in targets])
    run.write(out/'proof.json',dict(actual_affected_input_groups=len(affected),actual_occurrences=sum(map(len,affected)),static_mismatch_occurrences=24,
        actual_prior_probe_input_hashes=len(probe_hashes),actual_prior_probe_affected_groups=len(probe_hashes&affected_hash),actual_target_cohorts=len(targets)))
    run.write(private/'v3-static-few-cross-01/target-cohorts.json',targets)
    (out/'provenance.md').write_text('Actual ordered request hashes across seven measured V3 arms; group by exact input SHA rather than assumed period. '
        'Only aggregate counts and original request indices are exported. The ten affected input groups determine one fixed target each. '
        'Seven nearby distinct unchanged inputs across all observed arms are selected for each targeted cohort, then held fixed on a pinned rank '
        'for later diagnostics. No formal request is removed. Repeated inputs and identical alternate outputs do not prove the numerical cause.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();analyze(a.root,a.out)
