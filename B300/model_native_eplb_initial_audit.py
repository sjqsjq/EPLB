"""Audit actual native +16 EPLB output disagreements before any first reorder and initial layout evidence."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

import engine
from model_formal_arm_report import native_eplb_evidence,write_csv
from models import MODELS
import run

CASES=(('v3','03'),('glm53','04'),('v41flash','07'))


def records(path):
    return [json.loads(line) for line in (path/'requests.jsonl').open()]


def arg(argv,key,default=None):
    return argv[argv.index(key)+1] if key in argv else default


def report(root,out):
    private=(root/'private').resolve();rows=[];positions=[];layouts=[]
    for model,session in CASES:
        folder=private/f'{model}-fixed-cohort-{session}';spec=MODELS[model]
        for domain in ('prover','book'):
            base=folder/f'{domain}-identity'
            if not (base/'requests.jsonl').is_file():continue
            refs={r['index']:r for r in records(base)}
            for arm in ('eplb','static'):
                path=folder/f'{domain}-{arm}'
                if not (path/'summary.json').is_file() or not (path/'requests.jsonl').is_file():continue
                summary=run.read(path/'summary.json');launch=run.read(path/'launch.json')
                width=int(arg(launch['argv'],'--ep-num-redundant-experts','0'));events,full,timed=native_eplb_evidence(path,summary)
                first_start=min((r['lower_s_from_first_send'] for r in events if r['ordinal']==1 and r['event']=='start'),default=None)
                first_ends=[r for r in events if r['ordinal']==1 and r['event']=='end']
                first_end=max((r['upper_s_from_first_send'] for r in first_ends),default=None) if len({r['rank'] for r in first_ends})==8 else None
                initial_config=None;static_maps={}
                for line in (path/'server.log').open(errors='replace'):
                    if 'server_args=' in line:
                        match=re.search(r"(?:init_expert_location=|'init_expert_location':\s*)'([^']+)'",line)
                        if match:initial_config='trivial' if match[1]=='trivial' else 'frozen_profile' if match[1].endswith('.json') else 'other'
                    if match:=re.search(r'\[B300\] static map verified rank=([0-7]) sha=([a-f0-9]{64})',line):
                        static_maps[int(match[1])]=match[2]
                actual=[r for r in records(path) if 'output_sha256' in r and not r.get('error')]
                pre_count=pre_diff=after_count=after_diff=total_diff=0
                for record in actual:
                    ref=refs[record['index']]
                    if record['input_sha256']!=ref['input_sha256']:raise ValueError('Native EPLB workload differs')
                    diff=record['output_sha256']!=ref['output_sha256'];total_diff+=diff
                    before=first_start is not None and record['end_s']<first_start
                    after=first_end is not None and record['start_s']>first_end
                    pre_count+=before;pre_diff+=before and diff;after_count+=after;after_diff+=after and diff
                    if diff:
                        positions.append(dict(model=model,domain=domain,arm=arm,index=record['index'],
                         start_s=record['start_s'],completion_s=record['end_s'],before_first_observed_rebalance_start=before,
                         sent_after_first_all_rank_rebalance_end=after))
                rows.append(dict(model=model,domain=domain,arm=arm,redundant_experts=width,
                    rebalance_interval=arg(launch['argv'],'--eplb-rebalance-num-iterations'),initial_layout_config=initial_config,
                    ordered_successful_outputs=len(actual),exact_to_native=len(actual)-total_diff,mismatches=total_diff,
                    first_any_rank_rebalance_start_lower_s=first_start,first_all_rank_rebalance_end_upper_s=first_end,
                    completed_before_first_rebalance=pre_count if first_start is not None else None,
                    mismatches_before_first_rebalance=pre_diff if first_start is not None else None,
                    submitted_after_first_rebalance=after_count if first_end is not None else None,
                    mismatches_after_first_rebalance=after_diff if first_end is not None else None,
                    actual_allrank_rebalances=full,definitely_timed_rebalances=timed,observed_req_s=summary.get('requests_per_s')))
                expected_shift=None;extra_replicas=None
                if initial_config=='trivial' and width and (spec.experts+width)%8==0:
                    # Published source init_trivial constructs arange(physical_width) % logical_width.
                    original=np.arange(spec.experts)//(spec.experts//8)
                    new=np.arange(spec.experts)//((spec.experts+width)//8)
                    expected_shift=int(np.count_nonzero(original!=new))
                    extra_replicas=' '.join(map(str,np.arange(width)%spec.experts))
                source=Path(launch['flags']['PYTHONPATH'])/'sglang/srt/eplb/expert_location.py'
                layouts.append(dict(model=model,domain=domain,arm=arm,initial_config=initial_config,
                    source_sha256=run.sha(source) if source.is_file() else '',actual_verified_static_map_ranks=len(static_maps),
                    actual_static_map_digest_consistent=len(static_maps)==8 and len(set(static_maps.values()))==1,
                    expected_trivial_rank_shifts_from_source_per_layer=expected_shift,
                    expected_extra_logical_replicas_from_source=extra_replicas,
                    actual_initial_dynamic_map_snapshot_available=False if arm=='eplb' else None))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'summary.csv',rows);write_csv(out/'mismatch-positions.csv',positions);write_csv(out/'initial-layout-evidence.csv',layouts)
    (out/'provenance.md').write_text('Actual prior native redundant-expert runs compared with each separately paired native '
      'Identity stream. Conservative first start uses the earliest rank log second; first end requires all eight ranks. '
      'The complete requests before the first observed reorder boundary can distinguish initialization/path differences from '
      'later dynamic rebalancing. With no observed first start, before/after values are unclassified, not asserted zero. '
      'Actual initial dynamic map snapshots were not captured in historical runs. For configured trivial initialization, '
      'the exact source arange modulo rule predicts an initial physical rank repartition and extra replicas; these are '
      'source-derived expectations, not observed mapping snapshots. Static map verification records are shown when available.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report(a.root,a.out)
