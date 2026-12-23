"""Native-combine V3 online single early route window; full-stream throughput screen."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

import numpy as np

import client
import engine
from model_formal_arm_report import evidence,write_csv
import run

CAP=1767296
SAMPLES=16


def paths(root,budget,attempt=1,domain='prover',count=4096):
    private=(root/'private').resolve()
    suffix='' if domain=='prover' else '-'+domain
    if count!=4096:suffix+=f'-{count}'
    return private,private/'v3-fixed-cohort-06',private/f'v3-native-one-shot-{budget}-{attempt:02d}{suffix}'


def replace(text,anchor,new):
    if text.count(anchor)!=1:raise ValueError(f'Unexpected source anchor: {anchor[:90]}')
    return text.replace(anchor,new)


def prepare(root,budget,attempt=1,domain='prover',count=4096):
    private,prior,folder=paths(root,budget,attempt,domain,count);folder.mkdir(exist_ok=False)
    runtime=folder/'runtime';shutil.copytree(prior/'runtime',runtime,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    controller=runtime/'sglang/srt/managers/pb_oeplb/controller.py';code=controller.read_text()
    code=replace(code,'        cfg.max_total_ops = 32\n','')
    # The controller is armed only after the native readiness warmup drains.
    anchor='        self._sample_token_count = 0\n        if self._padding_work is None:'
    code=replace(code,anchor,'''        self._sample_token_count = 0
        if not getattr(self, '_one_shot_armed', False):
            from pathlib import Path
            self._one_shot_armed = Path(__import__('os').environ['B300_ONE_SHOT_ARM']).exists()
        if not self._one_shot_armed or getattr(self, '_one_shot_done', False):
            self._seal_sample = False
            self._should_record_this_batch = False
            self.requires_eager_routing = False
            return
        if self._padding_work is None:''')
    code=replace(code,'        self._finish_route_sample()\n        self._forward_id += 1', '''        one_shot_sample = self._seal_sample
        self._finish_route_sample()
        self._forward_id += 1''')
    anchor='''            self._steps_since_last_check += 1
            if self._steps_since_last_check == self._aero.window_size:
                self._steps_since_last_check = 0
                self._evaluate_aero_window()
            return'''
    code=replace(code,anchor,'''            if one_shot_sample:
                self._one_shot_samples = getattr(self, '_one_shot_samples', 0) + 1
                if self._one_shot_samples == 16:
                    self._one_shot_done = True
                    self._evaluate_aero_window()
                    logger.info("[B300-ONE-SHOT] freeze rank=%d forward=%d samples=16 pairs=%d at_ns=%d",
                                self._rank, self._forward_id, self.total_swaps, time.time_ns())
            return''')
    start=code.index('        if decision.should_plan and stats.eligible.any():',code.index('    def _evaluate_aero_window'))
    end=code.index('        self._clear_loads()',start)
    code=code[:start]+'''        if samples != 16:
            raise RuntimeError(f"Expected 16 effective prefill samples, got {samples}")
        if stats.eligible.any():
            plan = build_swap_plan(work, mapping, self.ep_size, blocks, self.cfg.max_total_ops)
        if self._rank == 0:
            import os
            import numpy as np
            from pathlib import Path
            dest = Path(os.environ['B300_ONE_SHOT_ARM']).parent
            np.savez_compressed(dest / 'actual-route-window.npz', raw=raw.cpu().numpy(),
                                padded=work, initial_mapping=mapping, blocks=blocks)
            import json
            with (dest / 'actual-plan.json').open('w') as fp:
                json.dump([dict(layer=int(op.layer_id), a=int(op.logical_a), b=int(op.logical_b)) for op in (plan.swaps if plan else [])], fp)
            logger.info("[B300-ONE-SHOT] actual samples=%d raw_tokens=%d eligible_layers=%d plan_steps=%d planned_pairs=%d",
                        samples, int(logical[3].sum()) // 8, int(stats.eligible.sum()), plan.steps if plan else 0, len(plan.swaps) if plan else 0)
'''+code[end:]
    anchor='''            issued = self._issue_swap(plan.swaps)
            if issued and self.cfg.experiment_variant == "immediate16":
                # Keep the transport identical; remove only the intervening forward.
                self.finish_pending_migration()'''
    code=replace(code,anchor,'''            batches = [plan.swaps]
            while batches:
                batch = batches.pop(0)
                if self._issue_swap(batch):
                    self.finish_pending_migration()
                elif len(batch) > 1:
                    split = len(batch) // 2
                    batches[0:0] = [batch[:split], batch[split:]]
                else:
                    raise RuntimeError("One-shot single-pair migration could not stage")''')
    # Verify the live map/inverse after each real weight transaction, independent of full payload hashing.
    code=replace(code,'        if ipc is not None and getattr(ipc, "verify_bytes", False) is True:', '        if ipc is not None:')
    code=replace(code,'            logger.info("[AERO-DIAGNOSTIC] published mapping audit passed")','''            logger.info("[AERO-DIAGNOSTIC] published mapping audit passed")
            logger.info("[B300-ONE-SHOT] live map rank=%d digest=%s changed=%d at_ns=%d", self._rank,
                        digest.hex(), int((p2l != logical_ids).sum()), time.time_ns())''')
    compile(code,str(controller),'exec');controller.write_text(code)
    swapper=controller.parent/'async_swapper.py';code=swapper.read_text()
    anchor='''            torch.cuda.current_stream(self.device).synchronize()
            if pending.expected_hashes is not None:'''
    code=replace(code,anchor,'''            torch.cuda.current_stream(self.device).synchronize()
            received_bytes = sum(t.numel() * t.element_size() for t, _ in pending.receives)
            sent_bytes = sum(t.numel() * t.element_size() for t, _, _, _ in pending.sends)
            # Check largest and smallest received live tensor against completed staging, covering weight and scale.
            checked = 0
            if pending.receives:
                ordered = sorted(pending.receives, key=lambda p: p[0].numel() * p[0].element_size())
                for destination, offset in (ordered[0], ordered[-1]):
                    staged = self.typed_view(pending.buffer, offset, destination)
                    if not torch.equal(destination.contiguous().view(torch.uint8), staged.contiguous().view(torch.uint8)):
                        raise RuntimeError("Live one-shot weight/scale copy differs from completed staging")
                    checked += 1
            logger.info("[B300-ONE-SHOT] installed rank=%d tensors=%d sent_bytes=%d received_bytes=%d sampled_live_tensors=%d",
                        self.rank, len(pending.receives), sent_bytes, received_bytes, checked)
            if pending.expected_hashes is not None:''')
    compile(code,str(swapper),'exec');swapper.write_text(code)
    stream=private/f'v3-fixed-formal-input-01/{domain}-{count}-1024-1.jsonl'
    _,workload=client.prepare(stream)
    extra={}
    if count!=4096:
        meta=run.read(stream.with_suffix('.build.json'));extra['extended_workload']=meta
        extra['first_4096_same_input']=sum(json.loads(x)['input_sha256']==json.loads(y)['input_sha256'] for x,y in zip(stream.open(),(private/f'v3-fixed-formal-input-01/{domain}-4096-1024-1.jsonl').open()))
        if extra['first_4096_same_input']!=4096:raise ValueError('Extended frozen prefix differs')
    run.write(folder/'manifest.json',dict(budget=budget,domain=domain,samples=SAMPLES,full_stream_requests=count,workload_sha256=workload['workload_sha256'],concurrency=128,capacity=CAP,
        actual_native_source='v3-fixed-cohort-06/prover-aero',native_combine=True,zero_redundancy=True,one_search=True,
        controller_sha256=run.sha(controller),swapper_sha256=run.sha(swapper),fixed_reference='v3-fixed-cohort-06' if domain=='prover' else 'fresh matched 06 runtime identity plus v3-fixed-cohort-03/book-identity',
        no_serial_probes=True,output_equality_gate=False,minimum_improvement_pct=5,**extra))


def execute(root,budget,end,attempt=1,domain='prover',arm='aero',count=4096):
    private,prior,folder=paths(root,budget,attempt,domain,count);dest=folder/arm;dest.mkdir(exist_ok=False)
    launch=run.read(prior/('prover-aero' if arm=='aero' else 'prover-repeat')/'launch.json');cmd,flags=launch['argv'],launch['flags']
    flags.update(PYTHONPATH=str(folder/'runtime'),B300_ONE_SHOT_ARM=str(dest/'arm'),AERO_VERIFY_MIGRATION_BYTES='0')
    if any(flags[k]!='0' for k in ('AERO_CANONICAL_MOE_SUM','AERO_NATIVE_RANK_REDUCE','AERO_VIRTUAL_RANK_SUM')):raise ValueError('Native combine required')
    if arm=='aero':
        if (domain=='book' or count!=4096) and not run.read(folder/'identity/native-gate.json')['actual_native_control_gate']:raise ValueError('Fresh matched Book identity required')
        cmd[cmd.index('--pb-oeplb-max-total-ops')+1]=str(budget)
    # The old 0.8 fraction can profile 128 tokens below the identical requested cap.
    # Slightly over-reserve, then enforce the same explicit usable token limit.
    cmd[cmd.index('--mem-fraction-static')+1]='0.801'
    cmd.extend(('--max-total-tokens',str(CAP)))
    stream=private/f'v3-fixed-formal-input-01/{domain}-{count}-1024-1.jsonl';jobs,config=client.prepare(stream)
    expected=run.read(folder/'manifest.json')['workload_sha256'] if count!=4096 else (launch['workload_sha256'] if domain=='prover' else run.read(private/'v3-fixed-cohort-03/book-identity/launch.json')['workload_sha256'])
    if config['workload_sha256']!=expected:raise ValueError('Frozen workload differs')
    launch['workload_sha256']=expected
    config.update(concurrency=128,probes=0);run.write(dest/'launch.json',launch)
    url=f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}";run.event(folder,'starting',trial=arm)
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,(root/'models/v3').resolve(),dest/'server.log',min(end-2700,time.time()+480))
            actual_pool={int(m[1]) for m in re.finditer(r'KV Cache is allocated\..*?#tokens:\s*(\d+)',(dest/'server.log').read_text(errors='replace'))}
            if actual_pool!={CAP}:raise RuntimeError(f'Actual token pool differs from matched native: {actual_pool}')
            (dest/'arm').touch();run.event(folder,'measuring',trial=arm)
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs,128,1,120))
            with (dest/'requests.jsonl').open('wb') as fp:
                for row in rows:fp.write(client.encode(row)+b'\n')
            run.write(dest/'summary.json',client.summarize(config,rows,timing))
        finally:
            run.stop(proc);run.write(dest/'audit.json',engine.audit(dest/'server.log',arm))
    run.event(folder,'done',trial=arm)


def report_identity(root,budget,out,attempt=1,domain='book',count=4096):
    private,_,folder=paths(root,budget,attempt,domain,count);dest=folder/'identity'
    ref=private/'v3-fixed-cohort-03/book-identity' if domain=='book' else private/'v3-fixed-cohort-06/prover-identity'
    summary=run.read(dest/'summary.json');older=run.read(ref/'summary.json');audit=run.read(dest/'audit.json')
    ranks,rank_ok=evidence(dest,'identity');actual=[json.loads(line) for line in (dest/'requests.jsonl').open()]
    known=[json.loads(line) for line in (ref/'requests.jsonl').open()]
    complete=bool(summary['valid'] and len(actual)==count and all(r.get('input_tokens')==1024 and r.get('output_tokens')==1 and 'error' not in r for r in actual))
    exact=round(len(known)*client.agreement(actual[:len(known)],known)) if complete else None
    pool=bool(len(ranks)==8 and all(r['kv_tokens']==CAP for r in ranks))
    native=bool(rank_ok and not any(audit[k] for k in ('sampled_forwards','searches','issued_pairs','commits','eplb_updates')))
    passed=bool(complete and pool and native and summary['workload_sha256']==(older['workload_sha256'] if count==4096 else run.read(folder/'manifest.json')['workload_sha256']))
    result=dict(domain=domain,actual_request_count=count,actual_native_control_gate=passed,actual_complete_workload=complete,actual_same_capacity=pool,actual_native_no_updates=native,
        actual_completed=summary['completed'],actual_output_exact_to_older_native_prefix=exact,older_native_prefix_requests=len(known),actual_req_s=summary['requests_per_s'],older_native_req_s=older['requests_per_s'],
        required_aero_req_s=1.05*max(summary['requests_per_s'],older['requests_per_s']))
    out.mkdir(parents=True,exist_ok=False);run.write(out/'gate.json',result);write_csv(out/'summary.csv',[result]);write_csv(out/'rank-evidence.csv',ranks)
    run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    (out/'provenance.md').write_text('Actual native 0/0 DeepSeek-V3 control using the same isolated 06 runtime, explicit matched KV cap and fixed complete request stream. No probes or AERO updates. Natural differences to the existing same-stream native control are preserved. Both rates determine the faster reference threshold.\n')
    run.write(dest/'native-gate.json',result);return result


def report(root,budget,out,attempt=1,domain='prover',count=4096):
    private,prior,folder=paths(root,budget,attempt,domain,count);dest=folder/'aero';out.mkdir(parents=True,exist_ok=False)
    summary=run.read(dest/'summary.json') if (dest/'summary.json').exists() else {}
    refs=[folder/'identity'] if count!=4096 else ([prior/'prover-identity',prior/'prover-repeat'] if domain=='prover' else [folder/'identity',private/'v3-fixed-cohort-03/book-identity'])
    reference_summaries=[run.read(ref/'summary.json') for ref in refs]
    reference_rates=[r['requests_per_s'] for r in reference_summaries]
    floor=run.read(prior/'prover-identity/summary.json')['requests_per_s'] if count!=4096 else None
    fastest=max(reference_rates+([floor] if floor is not None else []));threshold=fastest*1.05
    actual_rows=[json.loads(line) for line in (dest/'requests.jsonl').open()] if (dest/'requests.jsonl').exists() else []
    lengths_ok=len(actual_rows)==count and all(r.get('input_tokens')==1024 and r.get('output_tokens')==1 and 'error' not in r for r in actual_rows)
    exact=[];mismatches=[]
    if lengths_ok:
        for ref in refs:
            rows=[json.loads(line) for line in (ref/'requests.jsonl').open()]
            exact.append(round(count*client.agreement(actual_rows,rows)))
            if ref==refs[0]:mismatches=[dict(index=r['index'],actual_output_matches_native=False) for r,b in zip(actual_rows,rows) if r['output_sha256']!=b['output_sha256']]
    ranks,transaction_ok=evidence(dest,'aero')
    pool_ok=len(ranks)==8 and all(r['kv_tokens']==CAP for r in ranks)
    native_pool_ok=all(len(rr)==8 and ok and all(r['kv_tokens']==CAP for r in rr) for rr,ok in (evidence(ref,'identity') for ref in refs))
    audit=run.read(dest/'audit.json') if (dest/'audit.json').exists() else {}
    live={r:[] for r in range(8)};installed={r:[] for r in range(8)};freezes={};window=[];actual_budgets=set()
    for line in (dest/'server.log').open(errors='replace'):
        if m:=re.search(r'\[AERO\] TRACK: window=\d+ recovery=\d+ budget=(\d+)',line):actual_budgets.add(int(m[1]))
        if m:=re.search(r'\[B300-ONE-SHOT\] live map rank=(\d+) digest=([a-f0-9]{64}) changed=(\d+) at_ns=(\d+)',line):
            live[int(m[1])].append(dict(digest=m[2],changed_slots=int(m[3]),commit_ns=int(m[4])))
        if m:=re.search(r'\[B300-ONE-SHOT\] installed rank=(\d+) tensors=(\d+) sent_bytes=(\d+) received_bytes=(\d+) sampled_live_tensors=(\d+)',line):
            installed[int(m[1])].append(dict(tensors=int(m[2]),sent_bytes=int(m[3]),received_bytes=int(m[4]),sampled_live_tensors=int(m[5])))
        if m:=re.search(r'\[B300-ONE-SHOT\] freeze rank=(\d+) forward=(\d+) samples=(\d+) pairs=(\d+) at_ns=(\d+)',line):
            freezes[int(m[1])]=dict(forward=int(m[2]),samples=int(m[3]),pairs=int(m[4]),freeze_ns=int(m[5]))
        if m:=re.search(r'\[B300-ONE-SHOT\] actual samples=(\d+) raw_tokens=(\d+) eligible_layers=(\d+) plan_steps=(\d+) planned_pairs=(\d+)',line):
            window.append(tuple(map(int,m.groups())))
    planned=[];route_ok=False;layer_rows=[];digest=None;changed=0
    if (dest/'actual-plan.json').exists() and (dest/'actual-route-window.npz').exists():
        planned=run.read(dest/'actual-plan.json')
        with np.load(dest/'actual-route-window.npz') as d:
            raw=d['raw'];padded=d['padded'];mapping=d['initial_mapping'].copy();original=mapping.copy();totals=raw.sum(axis=1)
            route_ok=bool(raw.shape==padded.shape==mapping.shape==(61,256) and not raw[:3].any() and not padded[:3].any()
                and totals[3]>0 and totals[3]%8==0 and np.all(totals[3:]==totals[3]) and np.all(mapping==np.arange(256))
                and len(window)==1 and window[0][0]==16 and window[0][1]==totals[3]//8 and window[0][3]<=budget and window[0][4]==len(planned))
            for op in planned:
                l=op['layer'];a=int(np.flatnonzero(mapping[l]==op['a'])[0]);b=int(np.flatnonzero(mapping[l]==op['b'])[0]);mapping[l,a],mapping[l,b]=mapping[l,b],mapping[l,a]
            changed=int((original!=mapping).sum());digest=hashlib.sha256(mapping.tobytes()).hexdigest()
            for layer in range(3,61):
                work=padded[layer];after=work[mapping[layer]];layer_rows.append(dict(physical_layer=layer,actual_raw_assignments=int(totals[layer]),
                    actual_padded_rows=int(work.sum()),initial_peak=int(work.reshape(8,32).sum(1).max()),planned_peak=int(after.reshape(8,32).sum(1).max()),
                    planned_pair_count=sum(op['layer']==layer for op in planned)))
    first=summary.get('start_unix_ns',0);last=summary.get('end_unix_ns',0)
    final_maps=bool(changed and digest and all(live[r] and live[r][-1]['digest']==digest and live[r][-1]['changed_slots']==changed for r in range(8)))
    weights=bool(all(installed[r] and len(installed[r])==len(live[r]) and all((x['sampled_live_tensors']==2 if x['tensors'] else x['sampled_live_tensors']==0) for x in installed[r]) for r in range(8)))
    sent=sum(x['sent_bytes'] for rr in installed.values() for x in rr);received=sum(x['received_bytes'] for rr in installed.values() for x in rr)
    timed=bool(first and last and all(first<=x['commit_ns']<=last for rr in live.values() for x in rr) and all(live.values()))
    frozen=bool(set(freezes)==set(range(8)) and len({r['forward'] for r in freezes.values()})==1 and all(r['samples']==16 and r['pairs']==len(planned)>0 and first<=r['freeze_ns']<=last for r in freezes.values()))
    complete=bool(summary.get('valid') and lengths_ok and len(exact)==len(refs) and all(summary.get('workload_sha256')==s['workload_sha256'] for s in reference_summaries))
    real=bool(route_ok and transaction_ok and final_maps and weights and sent==received>0 and timed and frozen and audit.get('committed_pairs')==len(planned)>0 and audit.get('sampled_forwards')==16 and audit.get('searches')==1 and not audit.get('eplb_updates'))
    rate=summary.get('requests_per_s');qualifies=bool(complete and pool_ok and native_pool_ok and real and rate is not None and rate>=threshold)
    result=dict(domain=domain,qualifying_throughput=qualifies,actual_complete_workload=complete,actual_same_capacity=pool_ok and native_pool_ok,
        actual_online_transaction_verified=real,actual_route_window_verified=route_ok,actual_map_inverse_verified=final_maps,
        actual_live_weight_copy_verified=weights,actual_timed_migration=timed,actual_sampling_stopped=frozen,
        actual_configured_budget=next(iter(actual_budgets)) if len(actual_budgets)==1 else None,actual_planned_pairs=len(planned),actual_changed_slots=changed,actual_sent_bytes=sent,actual_received_bytes=received,
        actual_completed=summary.get('completed'),actual_output_exact_to_native_identity=exact[0] if exact else None,
        actual_output_exact_to_native_repeat=exact[1] if len(exact)>1 else None,native_identity_req_s=reference_rates[0],native_repeat_req_s=reference_rates[1] if len(reference_rates)>1 else None,
        actual_request_count=count,shorter_native_conservative_floor_req_s=floor,
        required_req_s=threshold,actual_req_s=rate,observed_pct_vs_faster_native=100*(rate/fastest-1) if rate else None,
        actual_first_commit_s=min((x['commit_ns']-first)/1e9 for rr in live.values() for x in rr) if timed else None,
        actual_last_commit_s=max((x['commit_ns']-first)/1e9 for rr in live.values() for x in rr) if timed else None)
    run.write(out/'gate.json',result);write_csv(out/'summary.csv',[result]);write_csv(out/'rank-evidence.csv',ranks);write_csv(out/'route-window-layers.csv',layer_rows)
    write_csv(out/'migration-evidence.csv',[dict(rank=r,ordinal=i,**irow,**mrow) for r in range(8) for i,(irow,mrow) in enumerate(zip(installed[r],live[r]))])
    write_csv(out/'freeze-evidence.csv',[dict(rank=r,**v) for r,v in sorted(freezes.items())]);write_csv(out/'output-mismatches.csv',mismatches)
    run.write(out/'manifest.json',run.read(folder/'manifest.json'))
    (out/'provenance.md').write_text('Actual native-combine online V3 throughput-only screening under LOCAL-078. The true first 16 effective prefills are accumulated after native startup warmup. One bounded search is applied to all eligible layers. Live copy timing and map inverse audits are included in the full request-stream clock; no post hoc trimming or serial probes. Actual request lengths and natural output mismatch counts are retained. The sampled live tensor check verifies representative received tensors against completed staging; it is not the older exhaustive source-byte digest mode. Qualification uses actual same-capacity native controls and the real complete timed online transaction; extended Prover also requires the conservative shorter native throughput floor.\n')
    run.write(dest/'throughput-gate.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','run','report','report-identity'));p.add_argument('--root',type=Path,required=True);p.add_argument('--budget',type=int,required=True);p.add_argument('--until');p.add_argument('--out',type=Path);p.add_argument('--attempt',type=int,default=1);p.add_argument('--domain',choices=('prover','book'),default='prover');p.add_argument('--arm',choices=('identity','aero'),default='aero');p.add_argument('--count',type=int,default=4096);a=p.parse_args();os.umask(0o077)
    if a.action=='prepare':prepare(a.root,a.budget,a.attempt,a.domain,a.count)
    elif a.action=='report':print(json.dumps(report(a.root,a.budget,a.out,a.attempt,a.domain,a.count),indent=2))
    elif a.action=='report-identity':print(json.dumps(report_identity(a.root,a.budget,a.out,a.attempt,a.domain,a.count),indent=2))
    else:
        def interrupted(*_):raise TimeoutError('One-shot interrupted')
        signal.signal(signal.SIGTERM,interrupted);execute(a.root,a.budget,run.deadline(a.until),a.attempt,a.domain,a.arm,a.count)
