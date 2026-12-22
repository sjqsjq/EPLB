"""Offline raw rank-load replay of actual frozen diagnostic domain counts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def report(private,out):
    calibration=private/'q235-calibration-01'
    layouts={'identity':np.tile(np.arange(128),(94,1))}
    for name,path in (('historical',private/'local058-fixed-static-layout.json'),('datafore',calibration/'datafore.json'),('moetuner',calibration/'moetuner.json')):
        raw=path.read_bytes();mapping=np.asarray(json.loads(raw)['physical_to_logical_map'],dtype=np.int64)
        if mapping.shape!=(94,128) or not np.all(np.sort(mapping,axis=1)==np.arange(128)):
            raise ValueError('Expected one physical slot per logical expert')
        if name in ('datafore','moetuner') and hashlib.sha256(raw).hexdigest()!=json.loads(path.with_suffix('.stats.json').read_text())['sha256']:
            raise ValueError('Independent calibration layout hash differs')
        layouts[name]=mapping
    records={'prover':[],'book':[]}
    source=private/'q235-book-boundary-128-freeze-01/routes.jsonl'
    for line in source.open():
        r=json.loads(line);phase=r['phase'];count=np.asarray(r['logical_count'],dtype=np.float64)
        if phase=='prover' and r['window']==1:continue
        if phase=='prover_tail':phase='prover'
        if count.shape!=(94,128) or (count<0).any() or (count.sum(axis=1)<=0).any():
            raise ValueError('Invalid actual logical recorded counts')
        records[phase].append(count)
    rows=[];windows=[]
    for domain,counts in records.items():
        for name,mapping in layouts.items():
            values=[]
            for index,count in enumerate(counts):
                physical=np.take_along_axis(count,mapping,axis=1)
                rank_load=physical.reshape(94,8,16).sum(axis=2)
                ratio=rank_load.max(axis=1)/rank_load.mean(axis=1)
                values.extend(ratio)
                windows.append(dict(domain=domain,layout=name,window_index=index+1,mean_layer_peak_ratio=float(ratio.mean()),
                                    p90_layer_peak_ratio=float(np.quantile(ratio,.9)),max_layer_peak_ratio=float(ratio.max())))
            values=np.asarray(values)
            rows.append(dict(domain=domain,layout=name,windows=len(counts),layer_windows=len(values),mean_peak_ratio=float(values.mean()),
                             median_peak_ratio=float(np.median(values)),p90_peak_ratio=float(np.quantile(values,.9)),max_peak_ratio=float(values.max())))
    out.mkdir(parents=True,exist_ok=False)
    for name,table in (('summary.csv',rows),('windows.csv',windows)):
        with (out/name).open('x',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
    (out/'provenance.md').write_text('Offline raw logical-token load projection using actual sampled 1024-token inputs from the frozen two-domain diagnostic. The first Prover window is omitted for warmup; the same recorded complete windows and drained Prover tail feed every hypothetical no-replica static mapping (identity, historical-profile, independently calibrated DataFore-style and MoETuner-style). For each window and layer, physical slots are mapped to their actual EP8 rank, then peak raw token count divided by the mean. This is an offline mapping sensitivity measurement, rather than a timed service or padded-kernel work estimate. The independently calibrated layouts are verified against their earlier SHA-256 records. Raw per-expert counts remain private. Each window contributes all 94 layers, and all signed comparative effects can be inspected.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('private',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report(a.private,a.out)
