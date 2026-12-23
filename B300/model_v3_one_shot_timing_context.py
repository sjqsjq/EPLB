"""Compare actual full-flow and completion-ordinal timing for V3 throughput screens."""
import argparse
import json
from pathlib import Path

from model_formal_arm_report import write_csv
import run


def report(root,out):
    private=(root/'private').resolve();specs=[('native-identity','v3-fixed-cohort-06/prover-identity'),
        ('native-repeat','v3-fixed-cohort-06/prover-repeat'),('one-shot-32','v3-native-one-shot-300-01/aero'),
        ('one-shot-300-capacity-mismatch','v3-native-one-shot-300-02/aero'),('one-shot-96','v3-native-one-shot-96-01/aero')]
    table=[];rows=[]
    for arm,name in specs:
        path=private/name;summary=run.read(path/'summary.json');records=[json.loads(s) for s in (path/'requests.jsonl').open()]
        if len(records)!=4096 or any('error' in r for r in records):raise ValueError('Incomplete actual stream')
        times=sorted(r['end_s'] for r in records)
        gate=run.read(path/'throughput-gate.json') if (path/'throughput-gate.json').exists() else {}
        table.append(dict(arm=arm,full_req_s=summary['requests_per_s'],first_completion_s=times[0],completion_128_s=times[127],
            completion_512_s=times[511],completion_1024_s=times[1023],completion_4096_s=times[-1],
            first_actual_commit_s=gate.get('actual_first_commit_s'),actual_same_capacity=gate.get('actual_same_capacity',True)))
        for start in (128,512,1024,2048):
            rows.append(dict(arm=arm,first_completion_ordinal=start,last_completion_ordinal=4096,
                actual_duration_s=times[-1]-times[start-1],actual_interval_req_s=(4096-start)/(times[-1]-times[start-1])))
    out.mkdir(parents=True,exist_ok=False);write_csv(out/'full-flow.csv',table);write_csv(out/'completion-intervals.csv',rows)
    (out/'provenance.md').write_text('Actual full-flow records from five V3 runs. Completion ordinal intervals support diagnosis of amortization and timing; only the full request stream can qualify. The true 300-step arm has the recorded 128-token KV capacity mismatch and is diagnostic. Every request remains in the full-flow result. No tail-only qualification or estimated longer-flow measurement is made.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();report(a.root,a.out)
