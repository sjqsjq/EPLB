"""Actual completion-ordinal and logged compilation timing context for tuned Flash controls."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re

from model_formal_arm_report import write_csv
import run


def report(root,out):
    private=(root/'private').resolve();cases=[('default20_identity',private/'v41flash-fixed-cohort-20/prover-identity'),
        ('default20_repeat',private/'v41flash-fixed-cohort-20/prover-repeat'),('tuned64_identity',private/'v41flash-native-deepep64-c128-02/identity'),
        ('tuned64_aero',private/'v41flash-native-deepep64-c128-02/aero'),('tuned64_native_repeat',private/'v41flash-native-deepep64-c128-03/identity')]
    rows=[];compiles=[];ordinals=(1,128,256,512,1024,2048,4096)
    for name,path in cases:
        if not (path/'summary.json').is_file():continue
        s=run.read(path/'summary.json');data=[json.loads(line) for line in (path/'requests.jsonl').open()]
        if len(data)!=4096 or any('error' in r for r in data):continue
        times=sorted(r['end_s'] for r in data);start=s['start_unix_ns']/1e9;end=start+s['duration_s']
        for line in (path/'server.log').open(errors='replace'):
            if match:=re.search(r'Triton kernel .* took ([\d.]+) s to compile after serving started',line):
                stamp=re.match(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})',line)
                if stamp:
                    logged=dt.datetime.strptime(stamp[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc).timestamp()
                    duration=float(match[1]);compiles.append(dict(arm=name,logged_s_from_client_start=logged-start,reported_compile_s=duration,
                        possible_timed_overlap=logged+1>=start and logged-duration<=end))
        rows.append(dict(arm=name,actual_req_s=s['requests_per_s'],actual_first_completion_s=times[0],
            **{f'completion_{i}_s':times[i-1] for i in ordinals[1:]},actual_first_to_last_s=times[-1]-times[0],
            actual_512_to_last_s=times[-1]-times[511],possible_logged_compile_overlap=sum(r['possible_timed_overlap'] for r in compiles if r['arm']==name)))
    out.mkdir(parents=True,exist_ok=False);write_csv(out/'completion-intervals.csv',rows);write_csv(out/'logged-compile.csv',compiles)
    (out/'provenance.md').write_text('Actual ordered completion timestamps of every completed formal stream, compared at the same completion ordinals. '
        'The full measured duration still includes the initial request wave. Separately scan actual Triton serving-time compiler warnings, '
        'using one-second log timestamp uncertainty and reported durations. Absence of a warning is not proof that no other initialization or wait occurred. '
        'Historical default20 and tuned64 can differ in actual capacity; only the fresh same-config controls support a strict pair.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();report(a.root,a.out)
