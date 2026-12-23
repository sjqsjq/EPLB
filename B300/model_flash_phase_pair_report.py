"""Pair actual same-shape phase intervals from the warmed native identity and frozen-map control."""
import argparse
import csv
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import model_flash_native_phase_audit as phase
from model_formal_arm_report import write_csv
from model_flash_native_phase_retry import paths, assess
import run


def arm_report(root,arm,out):
    _,_,folder=paths(root);dest=folder/arm
    if not assess(root,arm):raise ValueError('Actual arm gate failed')
    expected=run.read(folder/'manifest.json')['prior_static_map_sha256'] if arm=='static' else None
    phase.report(root,out,folder_override=dest,static_sha=expected)
    run.write(out/'retry-gate.json',run.read(dest/'gate.json'))


def report(root,out):
    _,_,folder=paths(root);out.mkdir(parents=True,exist_ok=False)
    arms={}
    with TemporaryDirectory(dir=folder) as temp:
        for arm in ('identity','static'):
            dest=Path(temp)/arm
            arm_report(root,arm,dest)
            arms[arm]=list(csv.DictReader((dest/'rank-layer.csv').open()))
    a={(int(r['forward']),int(r['physical_layer']),int(r['rank'])):r for r in arms['identity']}
    b={(int(r['forward']),int(r['physical_layer']),int(r['rank'])):r for r in arms['static']}
    if set(a)!=set(b):raise ValueError('Actual phase forward/rank/layer coverage differs')
    fields=('dispatch_ms','experts_interval_ms','combine_ms','received_aligned')
    layers=[];forwards=[]
    for f in range(5,17):
        matches=[]
        for layer in range(40):
            keys=[(f,layer,r) for r in range(8)]
            matched=all(a[k]['global_tokens']==b[k]['global_tokens'] and a[k]['source_rows']==b[k]['source_rows'] for k in keys)
            matches.append(matched)
            row=dict(forward=f,physical_layer=layer,actual_same_batch_geometry=matched)
            for field in fields:
                old=max(float(a[k][field]) for k in keys);new=max(float(b[k][field]) for k in keys)
                row.update({field+'_identity_max_rank':old,field+'_static_max_rank':new,field+'_paired_change_pct':100*(new/old-1) if old else None})
            layers.append(row)
        keys=[(f,0,r) for r in range(8)];old=max(float(a[k]['full_forward_ms']) for k in keys);new=max(float(b[k]['full_forward_ms']) for k in keys)
        forwards.append(dict(forward=f,actual_all_layers_same_batch_geometry=all(matches),actual_matching_layers=sum(matches),
            identity_full_forward_max_rank_ms=old,static_full_forward_max_rank_ms=new,paired_change_pct=100*(new/old-1)))
    write_csv(out/'paired-layer.csv',layers);write_csv(out/'paired-forward.csv',forwards)
    summary=[]
    for field in fields:
        values=[r[field+'_paired_change_pct'] for r in layers if r['actual_same_batch_geometry'] and r[field+'_paired_change_pct'] is not None]
        summary.append(dict(metric=field,actual_matched_cells=len(values),median_paired_change_pct=median(values) if values else None,improved_cells=sum(v<0 for v in values)))
    values=[r['paired_change_pct'] for r in forwards if r['actual_all_layers_same_batch_geometry']]
    summary.append(dict(metric='full_forward_max_rank_ms',actual_matched_cells=len(values),median_paired_change_pct=median(values) if values else None,improved_cells=sum(v<0 for v in values)))
    write_csv(out/'summary.csv',summary)
    (out/'provenance.md').write_text('Actual paired instrumented native identity and independently frozen static Flash layout, same warmed source, '
        'same ordered prefix, capacity and bounded hooks. Both arms have exact outputs and zero online updates. '
        'Paired cells require identical actual global token geometry and per-rank source row counts. Each phase and full forward '
        'takes the slowest rank separately; peaks are never added across phases. Current-stream intervals retain the existing '
        'overlap and waits, and do not isolate pure kernel time. Matching geometry does not prove identical per-origin prompt membership. '
        'This is a phase diagnostic, without formal end-to-end throughput conclusions.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=('identity','static'));a=p.parse_args()
    if a.arm:arm_report(a.root,a.arm,a.out)
    else:report(a.root,a.out)
