"""Compare actual completion-ordinal intervals after observed all-rank publication."""
import argparse
import bisect
from pathlib import Path

import client
from model_commit_progress import actual_requests,commit_bounds
from model_formal_arm_report import write_csv


def report(left,right,out):
    observations=[]
    events=[]
    for label,path in (('reference',left),('candidate',right)):
        actual=actual_requests(path)
        if actual is None:
            raise ValueError('Complete original client observations required')
        summary,records,completion,start,_=actual
        commits=commit_bounds(path/'server.log',start)
        if not commits or any(c[3] is None for c in commits):
            raise ValueError('Actual all-rank commit timestamps required')
        timed=[c for c in commits if c[3]>=0 and c[4]<=summary['duration_s']]
        if not timed:
            raise ValueError('No definitely timed commits')
        for c in commits:
            number,pairs,cumulative,lower,upper=c
            events.append(dict(arm=label,ordinal=number,pairs=pairs,cumulative_pairs=cumulative,
                publication_lower_s=lower,publication_upper_s=upper,definitely_before_measurement=upper<=0,
                definitely_inside_measurement=lower>=0 and upper<=summary['duration_s'],
                completed_by_upper_bound=bisect.bisect_right(completion,max(0,upper))))
        observations.append((summary,records,completion,commits,timed))
    a,b=observations
    if a[0]['workload_sha256']!=b[0]['workload_sha256'] or any(x['input_sha256']!=y['input_sha256'] for x,y in zip(a[1],b[1])):
        raise ValueError('Client workloads differ')
    rows=[]
    for scope,index in (('after_first_actual_publication',3),('after_first_definitely_timed_publication',4)):
        # First completion strictly after the conservative latest rank publish bound in both arms.
        start=max(bisect.bisect_right(obs[2],max(0,obs[index][0][4])) for obs in observations)
        for first in range(start,4095,512):
            last=min(first+512,4095)
            count=last-first
            durations=[obs[2][last]-obs[2][first] for obs in observations]
            if min(durations)<=0:
                raise ValueError('Nonpositive completion interval')
            rows.append(dict(scope=scope,first_completion_ordinal=first+1,last_completion_ordinal=last+1,
                  completed_between_ordinals=count,reference_elapsed_s=durations[0],candidate_elapsed_s=durations[1],
                  reference_req_s=count/durations[0],candidate_req_s=count/durations[1],
                  candidate_pct_vs_reference=100*(durations[0]/durations[1]-1)))
    summary_rows=[]
    for label,obs in zip(('reference','candidate'),observations):
        summary,_,completion,commits,timed=obs
        summary_rows.append(dict(arm=label,first_actual_commit_lower_s=commits[0][3],first_actual_commit_upper_s=commits[0][4],
             first_timed_commit_lower_s=timed[0][3],first_timed_commit_upper_s=timed[0][4],actual_commits=len(commits),
             actual_pairs=sum(c[1] for c in commits),definitely_timed_pairs=sum(c[1] for c in timed),
             total_duration_s=summary['duration_s'],observed_requests_per_s=summary['requests_per_s'],
             exact_to_other=round(4096*client.agreement(a[1],b[1]))))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'summary.csv',summary_rows);write_csv(out/'commit-timing.csv',events);write_csv(out/'completion-intervals.csv',rows)
    (out/'provenance.md').write_text('Actual client completion timestamps sorted by completion ordinal; equal '
        'ordinal intervals contain the same count of completions in both arms. The first common interval starts '
        'strictly after each arm’s conservative all-rank publication upper bound. Startup publication timing '
        'and first definitely in-measurement publication are reported independently. These are observed '
        'completion-order intervals, not fixed GPU forward membership or direct isolated migration cost. '
        'Output agreement is checked on ordered request identities separately.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True,type=Path)
    p.add_argument('--candidate',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();report(a.reference,a.candidate,a.out)
