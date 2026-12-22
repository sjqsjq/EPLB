"""Bound request progress at actual commits and post-commit forward evidence."""
import argparse
import bisect
import re
from datetime import datetime,timezone
from pathlib import Path

if __package__:
    from . import qwen_prover_book_report as pb
else:
    import qwen_prover_book_report as pb

STAMP=re.compile(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)')
CADENCE=re.compile(r'\[AERO\] TRACK: window=(\d+) recovery=(\d+)')


def audit(paths,out):
    transitions,post=[],[]
    for path in paths:
        row=pb.export.read_run(path/'done.json')[0]
        pb.verify_service(path,row,concurrency=row['concurrency'],input_len=row['input_len'])
        pb.check(row['commits']>0,'Expected actual migration')
        events=pb.timings(path,row)
        meta=pb.run.read(path/'summary.json')
        origin=meta['start_unix_ns']/1e9;end=meta['end_unix_ns']/1e9-origin
        pb.check(abs(end-row['duration_s'])<=.02,'Client clock mismatch')
        sent=[r[0] for r in events];finished=sorted(r[1] for r in events)
        book_sent=sent[4096:];book_finished=sorted(r[1] for r in events[4096:])
        label=path.parent.parent.name
        issues,commits,windows,http=[],[],[],[]
        prefill={rank:[] for rank in range(8)};regular=recovery=None
        last_commit_line={}
        with (path/'server.log').open(errors='replace') as log:
            for index,line in enumerate(log):
                stamp=STAMP.search(line)
                if not stamp:
                    continue
                low=datetime.strptime(stamp[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()-origin
                if 'POST /generate HTTP' in line:
                    http.append(low)
                rank=pb.engine._RANK.search(line)
                if not rank:
                    continue
                r=int(rank[1])
                if 'Prefill batch,' in line:
                    prefill[r].append((index,low))
                if pb.engine._COMMIT.search(line):
                    last_commit_line[r]=index
                if r!=0:
                    continue
                if m:=CADENCE.search(line):
                    regular,recovery=map(int,m.groups())
                if m:=pb.engine._ISSUE.search(line):
                    issues.append((int(m[1]),int(m[2])))
                elif m:=pb.engine._COMMIT.search(line):
                    window,pairs=issues[len(commits)]
                    pb.check(pairs==int(m[1]),'Issue/commit pair counts differ')
                    commits.append((index,low,window,pairs))
                elif m:=pb.engine._WINDOW.search(line):
                    windows.append((index,low,int(m[1]),int(m[2]),m[3]))
        aligned=len(http)>=len(events) and all(abs(t-x)<=1.1 for t,x in zip(http[-len(events):],sent))
        pb.check(aligned and len(commits)==row['commits'] and set(last_commit_line)==set(range(8)),
                 'Unaligned client/server records or incomplete rank commits')
        def counts(index,low,window,pairs,kind):
            high=low+1
            result=dict(session=label,input_len=row['input_len'],concurrency=row['concurrency'],
                        event=kind,window=window,pairs=pairs,second_low_s=low,second_high_s=high)
            for name,series in (('sent',sent),('completed',finished),('book_sent',book_sent),('book_completed',book_finished)):
                result[name+'_lower']=bisect.bisect_left(series,low)
                result[name+'_upper']=bisect.bisect_left(series,high)
            return result
        possible=next((r for r in commits if r[1]+1>book_sent[0]),None)
        definite=next((r for r in commits if r[1]>=book_sent[0]),None)
        if possible is not None and possible!=definite:
            transitions.append(counts(*possible,'first_possible_book_commit'))
        if definite:
            transitions.append(counts(*definite,'first_definite_book_commit'))
        transitions.append(counts(*commits[-1],'last_commit'))
        last_i,last_low,last_window,_=commits[-1]
        later=[w for w in windows if w[0]>last_i and w[1]+1<=end]
        # The first evaluation after publication may contain a pre-publication
        # forward. Only later full windows are counted as an unambiguous lower bound.
        complete=later[1:]; sample_lower=sum(w[3] for w in complete)
        states={w[2]:w[4] for w in windows}
        forward_lower=sum(recovery if states[w[2]-1]=='RECOVER' else regular for w in complete) if regular and recovery else None
        for rank in range(8):
            rank_prefills=sum(i>last_commit_line[rank] and t<=end for i,t in prefill[rank])
            definite_prefills=sum(i>last_commit_line[rank] and t+1<=end for i,t in prefill[rank])
            post.append(dict(session=label,input_len=row['input_len'],concurrency=row['concurrency'],rank=rank,
                last_commit_window=last_window,last_commit_second_low_s=last_low,client_end_s=end,
                first_post_commit_evaluation=later[0][2] if later else None,fully_later_windows=len(complete),
                sampled_nonempty_forward_lower_bound=sample_lower,controller_forward_lower_bound=forward_lower,
                logged_rank_prefill_batches_after_commit_definite_by_client_end=definite_prefills,
                logged_rank_prefill_batches_after_commit_possible_by_client_end=rank_prefills,
                exact_new_layout_forward_count='unknown'))
    out.mkdir(parents=True,exist_ok=False)
    pb.save(out/'transition.csv',list(transitions[0]),transitions)
    pb.save(out/'post_last_commit.csv',list(post[0]),post)
    (out/'README.md').write_text(
        '# Two-domain transition evidence\n\n'
        'Actual eight-rank service and per-request output records are checked. The first definite '
        'BookCorpus commit has a server second interval entirely after the first Book submission; '
        'a boundary-straddling possible commit, if present, is separately listed. Counts are lower '
        'and upper bounds at the server second interval endpoints. Sent and client-completed counts '
        'are distinct, with both total and Book-only progress. They do not establish GPU scheduling '
        'order or service-side completion time.\n\n'
        'After the last commit, later complete controller windows wholly within measurement provide '
        'lower bounds on controller forward opportunities and nonempty sampled forwards. The first '
        'post-publication evaluation is excluded because its window may contain an old-layout forward. '
        'Per-rank prefill-batch log counts after its own last commit are separately observable. They '
        'are not summed across DP ranks, and omit other forward kinds. Logs lack exact global '
        'forward/placement identifiers, so the exact number of forwards using the final layout is '
        'unknown. No run is truncated or adjusted using the eventual endpoint.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials',nargs='+',type=Path);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();audit(args.trials,args.out)
