"""V3-only full stream baseline runner for LOCAL-079."""
import argparse, asyncio, hashlib, json, math, os, re, shutil, signal, subprocess, time
from pathlib import Path
import numpy as np
import client, engine, run
from model_formal_arm_report import evidence, write_csv, native_eplb_evidence
from model_commit_progress import commit_bounds

CAP=1767296

def paths(root,flow,arm):
    private=(root/'private').resolve()
    folder=private/f'v3-local079-{flow}-{arm}-01'
    return private,folder

def stream_path(private,flow):
    name={'prover':'prover-16384-1024-1','book':'book-16384-1024-1','dual':'prover_book-8192-1024-1','decode':'prover-4096-1024-128','c256':'prover-16384-1024-1'}[flow]
    return private/'v3-fixed-formal-input-01'/f'{name}.jsonl'

def check_profile(private,domain,stream):
    base=private/'v3-independent-calibration-01';profile=base/f'{domain}-profile.json';meta=run.read(profile.with_suffix('.metadata.json'))
    a={json.loads(s)['input_sha256'] for s in (base/f'{domain}-512-1024-1.jsonl').open()};b={json.loads(s)['input_sha256'] for s in stream.open()}
    if a&b or meta['profile_sha256']!=run.sha(profile):raise ValueError('Independent calibration overlaps test or profile differs')
    return profile,dict(calibration_unique=len(a),test_unique=len(b),overlap=0,profile_sha256=run.sha(profile),actual_native_forward_count=meta['actual_native_forward_count'])

def patch_location(cfg):
    loc=cfg/'sglang/srt/eplb/expert_location.py';code=loc.read_text()
    for physical,logical in (('physical_to_logical_map','logical_to_all_physical_map'),('physical_to_logical_map.to(server_args.device)','logical_to_all_physical_map.to(\n                server_args.device\n            )')):
        anchor=(f'        return ExpertLocationMetadata._init_raw(\n'
                f'            server_args=server_args,\n            ep_size=common["ep_size"],\n'
                f'            physical_to_logical_map={physical},\n'
                f'            logical_to_all_physical_map={logical},\n        )')
        if code.count(anchor)!=1:raise ValueError('Static mapping audit anchor missing')
        replacement=anchor.replace('return ExpertLocationMetadata','result = ExpertLocationMetadata')+"\n        actual = result.physical_to_logical_map_cpu\n        digest = __import__('hashlib').sha256(actual.to(torch.int32).contiguous().numpy().tobytes()).hexdigest()\n        logger.info(\"[B300] static map verified rank=%d sha=%s\", torch.distributed.get_rank(), digest)\n        return result"
        code=code.replace(anchor,replacement)
    compile(code,str(loc),'exec');loc.write_text(code)

def patch_eplb_diagnostic(cfg):
    updater=cfg/'sglang/srt/eplb/expert_location_updater.py';text=updater.read_text()
    anchor='            log_metrics=log_metrics,\n        )'
    if text.count(anchor)!=1:raise ValueError('EPLB layer diagnostic anchor differs')
    text=text.replace(anchor,anchor.replace('log_metrics=log_metrics,','log_metrics=log_metrics, layer_id=layer_id,'))
    anchor='    log_metrics: bool = False,\n):'
    if text.count(anchor)!=1:raise ValueError('EPLB diagnostic signature anchor differs')
    text=text.replace(anchor,'    log_metrics: bool = False,\n    layer_id: Optional[int] = None,\n):')
    anchor='        reqs = torch.distributed.batch_isend_irecv(p2p_ops)\n        for req in reqs:\n            req.wait()'
    replacement="        import json, os, time\n        from pathlib import Path\n        directory = Path(os.environ['B300_EPLB_DIAG_DIR'])\n        record = directory / f'rank-{rank}.jsonl'\n        if not (directory / f'rank-{rank}.done').exists():\n            with record.open('a') as fp:\n                fp.write(json.dumps(dict(layer=layer_id, phase='before_batch', time_ns=time.time_ns(), rank=rank,\n                    ops=[dict(op=op.op.__name__, peer=op.peer, shape=list(op.tensor.shape), dtype=str(op.tensor.dtype),\n                              contiguous=op.tensor.is_contiguous(), stride=list(op.tensor.stride())) for op in p2p_ops]))+'\\n')\n        reqs = torch.distributed.batch_isend_irecv(p2p_ops)\n        if not (directory / f'rank-{rank}.done').exists():\n            with record.open('a') as fp:fp.write(json.dumps(dict(layer=layer_id,phase='batch_return',rank=rank,time_ns=time.time_ns()))+'\\n')\n        for req in reqs:\n            req.wait()\n        if not (directory / f'rank-{rank}.done').exists():\n            with record.open('a') as fp:fp.write(json.dumps(dict(layer=layer_id,phase='all_wait_return',rank=rank,time_ns=time.time_ns()))+'\\n')"
    if text.count(anchor)!=1:raise ValueError('EPLB diagnostic P2P anchor differs')
    text=text.replace(anchor,replacement);compile(text,str(updater),'exec');updater.write_text(text)
    manager=cfg/'sglang/srt/eplb/eplb_manager.py';text=manager.read_text();anchor='        logger.info(msg)'
    text=text.replace(anchor,anchor+"\n        from pathlib import Path\n        import os\n        (Path(os.environ['B300_EPLB_DIAG_DIR']) / f'rank-{torch.distributed.get_rank()}.done').touch()");compile(text,str(manager),'exec');manager.write_text(text)


def patch_eplb_contiguous(cfg):
    updater=cfg/'sglang/srt/eplb/expert_location_updater.py';text=updater.read_text()
    anchor="""        reqs = torch.distributed.batch_isend_irecv(p2p_ops)
        for req in reqs:
            req.wait()"""
    replacement="""        # NCCL P2P expects contiguous tensors; preserve the native planner,
        # source/peer order, replica placement and live destination storage.
        packed_ops, copybacks = [], []
        for op in p2p_ops:
            if op.tensor.is_contiguous():
                packed_ops.append(op)
                continue
            if op.op == torch.distributed.isend:
                packed = op.tensor.contiguous()
            else:
                packed = torch.empty_like(op.tensor, memory_format=torch.contiguous_format)
                copybacks.append((op.tensor, packed))
            packed_ops.append(P2POp(op=op.op, tensor=packed, peer=op.peer, group=op.group, tag=op.tag))
        reqs = torch.distributed.batch_isend_irecv(packed_ops)
        for req in reqs:
            req.wait()
        for destination, packed in copybacks:
            destination.copy_(packed)
        torch.cuda.current_stream().synchronize()
        logger.info('[B300-LOCAL079-EPLB] rank=%d p2p_ops=%d packed=%d bytes=%d', rank, len(packed_ops),
                    sum(not op.tensor.is_contiguous() for op in p2p_ops),
                    sum(op.tensor.numel() * op.tensor.element_size() for op in packed_ops))"""
    if text.count(anchor)!=1:raise ValueError('EPLB P2P stage anchor differs')
    text=text.replace(anchor,replacement);compile(text,str(updater),'exec');updater.write_text(text)
    manager=cfg/'sglang/srt/eplb/eplb_manager.py';text=manager.read_text();anchor='        logger.info(msg)'
    if text.count(anchor)!=1:raise ValueError('Native manager audit anchor differs')
    text=text.replace(anchor,"        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata\n        actual = get_global_expert_location_metadata().physical_to_logical_map_cpu\n        expected = expert_location_metadata.physical_to_logical_map_cpu\n        if not __import__('torch').equal(actual, expected):\n            raise RuntimeError('Native EPLB live expert placement differs from computed layout')\n        digest = __import__('hashlib').sha256(actual.to(__import__('torch').int32).contiguous().numpy().tobytes()).hexdigest()\n        logger.info('[B300-LOCAL079-EPLB] native-canary-and-map rank=%d sha=%s', __import__('torch').distributed.get_rank(), digest)\n        logger.info(msg)");compile(text,str(manager),'exec');manager.write_text(text)

def patch_eplb_map_scope(cfg):
    manager=cfg/'sglang/srt/eplb/eplb_manager.py';text=manager.read_text()
    anchor='        update_layer_ids_chunks = self._compute_update_layer_ids_chunks()'
    replacement=anchor+"\n        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata\n        routed_layers = sorted({layer for chunk in update_layer_ids_chunks for layer in chunk})\n        dense_layers = sorted(set(range(expert_location_metadata.num_layers)) - set(routed_layers))\n        old_meta = get_global_expert_location_metadata()\n        old_dense = old_meta.physical_to_logical_map_cpu[dense_layers].clone()"
    if text.count(anchor)!=1:raise ValueError('Scoped EPLB audit anchor missing')
    text=text.replace(anchor,replacement)
    anchor="""        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        actual = get_global_expert_location_metadata().physical_to_logical_map_cpu
        expected = expert_location_metadata.physical_to_logical_map_cpu
        if not __import__('torch').equal(actual, expected):
            raise RuntimeError('Native EPLB live expert placement differs from computed layout')
        digest = __import__('hashlib').sha256(actual.to(__import__('torch').int32).contiguous().numpy().tobytes()).hexdigest()
        logger.info('[B300-LOCAL079-EPLB] native-canary-and-map rank=%d sha=%s', __import__('torch').distributed.get_rank(), digest)"""
    replacement="""        actual_meta = get_global_expert_location_metadata()
        actual = actual_meta.physical_to_logical_map_cpu
        expected = expert_location_metadata.physical_to_logical_map_cpu
        if not torch.equal(actual[dense_layers], old_dense):
            raise RuntimeError('Native EPLB altered an unrouted placeholder layer')
        for field in ('physical_to_logical_map', 'physical_to_logical_map_cpu', 'logical_to_all_physical_map',
                      'logical_to_all_physical_map_cpu', 'logical_to_all_physical_map_num_valid', 'logical_to_rank_dispatch_physical_map'):
            live = getattr(actual_meta, field)
            planned = getattr(expert_location_metadata, field)
            if live is not None and not torch.equal(live[routed_layers], planned[routed_layers]):
                raise RuntimeError(f'Native EPLB routed {field} differs from computed layout')
        digest = __import__('hashlib').sha256(actual.to(torch.int32).contiguous().numpy().tobytes()).hexdigest()
        dense_planner_diff = int((actual[dense_layers] != expected[dense_layers]).sum())
        logger.info('[B300-LOCAL079-EPLB] native-canary-and-map rank=%d sha=%s routed_layers=%d dense_planner_diff=%d',
                    torch.distributed.get_rank(), digest, len(routed_layers), dense_planner_diff)"""
    if text.count(anchor)!=1:raise ValueError('Original map audit anchor missing')
    text=text.replace(anchor,replacement);compile(text,str(manager),'exec');tmp=manager.with_suffix('.new');tmp.write_text(text);tmp.replace(manager)


def patch_search_timing(cfg):
    controller=cfg/'sglang/srt/managers/pb_oeplb/controller.py';text=controller.read_text()
    pattern=r'(?m)^( +)(plan = build_swap_plan\([^\n]+\))$'
    matches=list(re.finditer(pattern,text))
    if len(matches)!=1:raise ValueError('Planner timing anchor must occur once')
    match=matches[0];indent=match[1];line=match[2]
    replacement=(f'{indent}plan_start_ns = time.perf_counter_ns()\n{indent}{line}\n'
                 f'{indent}if self._rank == 0:\n{indent}    logger.info("[B300-LOCAL079] plan window=%d wall_ms=%.6f", self.window_count, (time.perf_counter_ns()-plan_start_ns)/1e6)')
    text=text[:match.start()]+replacement+text[match.end():];compile(text,str(controller),'exec');tmp=controller.with_suffix('.new');tmp.write_text(text);tmp.replace(controller)


def patch_eplb_alltoall(cfg):
    updater=cfg/'sglang/srt/eplb/expert_location_updater.py';text=updater.read_text()
    start=text.index('        if len(p2p_ops) == 0:',text.index('    def _execute_p2p_ops'))
    end=text.index('    def _execute_buffer2weight_copies',start)
    replacement="""        # Keep the exact native per-peer message ordering and replica planner.
        # Use one all-rank count exchange and a contiguous all-to-all payload
        # instead of the repeatedly stalled peer-by-peer NCCL grouping.
        world = torch.distributed.get_world_size()
        device = routed_experts_weights[0].device
        sends, receives = [[] for _ in range(world)], [[] for _ in range(world)]
        for op in p2p_ops:
            (sends if op.op == torch.distributed.isend else receives)[op.peer].append(op.tensor)
        def padded_size(tensor):
            n = tensor.numel() * tensor.element_size()
            return (n + 15) // 16 * 16
        send_sizes = [sum(padded_size(t) for t in peer) for peer in sends]
        recv_sizes = [sum(padded_size(t) for t in peer) for peer in receives]
        announced = torch.tensor(send_sizes, device=device, dtype=torch.int64)
        observed = torch.empty_like(announced)
        torch.distributed.all_to_all_single(observed, announced)
        local_mismatch = observed.cpu().tolist() != recv_sizes
        all_flags = torch.tensor([int(local_mismatch), int(bool(sum(send_sizes)))],device=device,dtype=torch.int32)
        torch.distributed.all_reduce(all_flags)
        bad_count,active_count = all_flags.cpu().tolist()
        if bad_count:
            raise RuntimeError('Native EPLB actual per-peer send/receive byte counts differ')
        if not active_count:
            return
        send = torch.empty(sum(send_sizes), device=device, dtype=torch.uint8)
        recv = torch.empty(sum(recv_sizes), device=device, dtype=torch.uint8)
        offset = 0
        for peer in sends:
            for tensor in peer:
                data = tensor.contiguous().reshape(-1).view(torch.uint8)
                send[offset:offset + data.numel()].copy_(data)
                offset += padded_size(tensor)
        torch.distributed.all_to_all_single(recv, send, output_split_sizes=recv_sizes, input_split_sizes=send_sizes)
        offset = 0
        for peer in receives:
            for tensor in peer:
                n = tensor.numel() * tensor.element_size()
                payload = recv[offset:offset + n].view(tensor.dtype).reshape(tensor.shape)
                tensor.copy_(payload)
                offset += padded_size(tensor)
        torch.cuda.current_stream().synchronize()
        logger.info('[B300-LOCAL079-EPLB] rank=%d p2p_ops=%d packed=%d bytes=%d', rank, len(p2p_ops),
                    sum(not op.tensor.is_contiguous() for op in p2p_ops),
                    sum(op.tensor.numel() * op.tensor.element_size() for op in p2p_ops))

"""
    text=text[:start]+replacement+text[end:];compile(text,str(updater),'exec');tmp=updater.with_suffix('.new');tmp.write_text(text);tmp.replace(updater)


def execute(root,flow,arm,end):
    private,folder=paths(root,flow,arm);folder.mkdir(exist_ok=False)
    stream=stream_path(private,flow);jobs,config=client.prepare(stream);concurrency=256 if flow=='c256' else 128
    prior=private/'v3-fixed-cohort-06';src=run.read(prior/('prover-aero' if arm in ('aero','oneshot','fixed16','fixed32','fixed64','near') else 'prover-repeat')/'launch.json');cmd,flags=src['argv'],src['flags']
    runtime_kind='near' if arm=='near' else ('static' if arm in ('static','datafore','moetuner') else ('aero-timing' if arm in ('aero','fixed16','fixed32','fixed64','near') else (arm if arm in ('eplbcontig','eplbcontig2','eplballtoall','eplbdiag') else 'native')))
    cfg=(private/'v3-local079-runtimes/oneshot-timing' if arm=='oneshot' else private/'v3-local079-runtimes'/runtime_kind)
    fresh_runtime=not cfg.exists()
    if fresh_runtime:
        cfg.parent.mkdir(exist_ok=True);shutil.copytree(prior/'runtime',cfg,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    (folder/'runtime').symlink_to(cfg,target_is_directory=True)
    flags.update(PYTHONPATH=str(cfg),AERO_VERIFY_MIGRATION_BYTES='0')
    if any(flags[k]!='0' for k in ('AERO_CANONICAL_MOE_SUM','AERO_NATIVE_RANK_REDUCE','AERO_VIRTUAL_RANK_SUM')):raise ValueError('Native combine required')
    proof={};redundancy=16 if arm in ('static','eplb','eplbcontig','eplbcontig2','eplballtoall','eplbdiag') else 0
    cmd[cmd.index('--ep-num-redundant-experts')+1]=str(redundancy)
    cmd[cmd.index('--mem-fraction-static')+1]='0.84' if redundancy else '0.801'
    cmd.extend(('--max-total-tokens',str(CAP)))
    if arm in ('static','datafore','moetuner'):
        domain='book' if flow=='book' else 'prover';profile,proof=check_profile(private,domain,stream)
        if flow=='dual':
            second,second_proof=check_profile(private,'book',stream);profile=private/'v3-local079-dual-styles'/'pooled-profile.json'
            profile.parent.mkdir(exist_ok=True);run.write(profile,dict(logical_count=(np.asarray(run.read(private/'v3-independent-calibration-01/prover-profile.json')['logical_count'])+np.asarray(run.read(second)['logical_count'])).tolist()))
            proof=dict(prover=proof,book=second_proof,actual_pooled_profile_sha256=run.sha(profile))
        if arm!='static':
            profile=private/f'v3-local079-{flow}-styles'/f'{arm}.json'
            if not profile.is_file():raise ValueError('Actual independently constructed map missing')
            stats=run.read(profile.with_suffix('.stats.json'));proof=dict(proof,style=stats)
        cmd.extend(('--init-expert-location',str(profile)))
        if fresh_runtime:
            patch_location(cfg)
    elif arm in ('eplb','eplbcontig','eplbcontig2','eplballtoall','eplbdiag'):
        cmd.extend(('--enable-eplb','--eplb-rebalance-num-iterations','100','--expert-distribution-recorder-buffer-size','32'))
        if arm in ('eplbcontig','eplbcontig2','eplballtoall'):
            flags['SGLANG_EXPERT_LOCATION_UPDATER_CANARY']='1'
            if fresh_runtime:
                patch_eplb_contiguous(cfg)
                if arm in ('eplbcontig2','eplballtoall'):patch_eplb_map_scope(cfg)
                if arm=='eplballtoall':patch_eplb_alltoall(cfg)
        elif arm=='eplbdiag':
            flags['B300_EPLB_DIAG_DIR']=str(folder/'diagnostic');(folder/'diagnostic').mkdir()
            if fresh_runtime:patch_eplb_diagnostic(cfg)
    elif arm=='oneshot':
        flags['B300_ONE_SHOT_ARM']=str(folder/'arm')
        cmd[cmd.index('--pb-oeplb-max-total-ops')+1]='300'
    elif arm in ('aero','fixed16','fixed32','fixed64','near'):
        if arm.startswith('fixed'):flags['AERO_EXPERIMENT_VARIANT']=arm
        if fresh_runtime:
            loc=cfg/'sglang/srt/managers/pb_oeplb/controller.py';code=loc.read_text();anchor='        cfg.max_total_ops = 32\n';assert code.count(anchor)==1;code=code.replace(anchor,'')
            code=code.replace('sorted(eligible, key=lambda i: (-stats.delta[i], i))[:8]', 'sorted(eligible, key=lambda i: (-stats.delta[i], i))')
            code=code.replace('layer_cap=8 selected=', 'all_eligible selected=')
            code=code.replace('if ipc is not None and getattr(ipc, "verify_bytes", False) is True:', 'if ipc is not None:')
            code=code.replace('logger.info("[AERO-DIAGNOSTIC] published mapping audit passed")','logger.info("[AERO-DIAGNOSTIC] published mapping audit passed")\n            logger.info("[B300-LOCAL079] live map rank=%d digest=%s changed=%d at_ns=%d", self._rank, digest.hex(), int((p2l != logical_ids).sum()), time.time_ns())')
            compile(code,str(loc),'exec');loc.write_text(code);patch_search_timing(cfg)
            verified=private/'v3-native-one-shot-300-01-16384/runtime/sglang/srt/managers/pb_oeplb/async_swapper.py'
            swapper=cfg/'sglang/srt/managers/pb_oeplb/async_swapper.py';swapper.write_text(verified.read_text().replace('[B300-ONE-SHOT]','[B300-LOCAL079]'))
        cmd[cmd.index('--pb-oeplb-max-total-ops')+1]='300'
        if arm=='near':
            profile=private/'v3-local079-prover-styles/near.json';cmd.extend(('--init-expert-location',str(profile)))
            proof=run.read(Path('B300/results/v3-local080-near-replay-01/selection.json'));proof['actual_layout_sha256']=run.sha(profile)
            if fresh_runtime:patch_location(cfg)
    config.update(concurrency=concurrency,probes=0)
    run.write(folder/'launch.json',dict(argv=cmd,flags=flags,workload_sha256=config['workload_sha256']))
    runtime_files=('eplb/expert_location.py','eplb/eplb_manager.py','eplb/expert_location_updater.py','managers/pb_oeplb/controller.py','managers/pb_oeplb/async_swapper.py','layers/moe/token_dispatcher/deepep.py')
    run.write(folder/'manifest.json',dict(flow=flow,arm=arm,workload=config,profile=proof,requested_pool=CAP,redundancy=redundancy,runtime_source_sha256={name:run.sha(cfg/'sglang/srt'/name) for name in runtime_files}))
    url='http://127.0.0.1:'+cmd[cmd.index('--port')+1];kind='static' if arm in ('static','datafore','moetuner') else ('aero' if arm in ('oneshot','fixed16','fixed32','fixed64','near') else ('eplb' if arm in ('eplbcontig','eplbcontig2','eplballtoall','eplbdiag') else ('identity' if arm=='repeat' else arm)))
    run.event(folder,'starting',trial=arm)
    with (folder/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        run.write(folder/'pid.json',dict(pid=proc.pid,started_ns=time.time_ns()))
        try:
            run.ready(proc,url,(root/'models/v3').resolve(),folder/'server.log',min(end-2700,time.time()+480))
            pool={int(x) for x in re.findall(r'KV Cache is allocated\..*?#tokens:\s*(\d+)',(folder/'server.log').read_text(errors='replace'))};run.write(folder/'actual-pool.json',dict(tokens=sorted(pool)))
            if arm=='oneshot':(folder/'arm').touch()
            run.event(folder,'measuring',trial=arm)
            rows,timing=asyncio.run(client.measure(url+'/generate',jobs,concurrency,config['output_len'],600 if flow=='decode' else 120,scenario=config['scenario'],idle_timeout=120 if flow=='decode' else None))
            with (folder/'requests.jsonl').open('wb') as fp:
                for row in rows:fp.write(client.encode(row)+b'\n')
            run.write(folder/'summary.json',client.summarize(config,rows,timing))
        finally:
            run.stop(proc);run.write(folder/'audit.json',engine.audit(folder/'server.log',kind))
    run.event(folder,'done',trial=arm)

def window_ledger(folder,out,summary):
    rows=[];issued={};plan_wall={}
    for line in (folder/'server.log').open(errors='replace'):
        rank=engine._RANK.search(line)
        if rank and int(rank[1])!=0:continue
        if m:=engine._WINDOW.search(line):
            h=re.search(r'headroom=([0-9.e+-]+)',line);ratio=re.search(r'worst_ratio=([0-9.e+-]+)',line)
            rows.append(dict(window=int(m[1]),actual_samples=int(m[2]),actual_state=m[3],actual_search_steps=int(m[4]),actual_candidate_checks=int(m[5]),
                actual_planned_pairs=int(m[6]),normalized_headroom=float(h[1]) if h else None,worst_ratio=float(ratio[1]) if ratio else None,timestamp_utc=line[1:20]))
        if m:=engine._ISSUE.search(line):issued[int(m[1])]=int(m[2])
        if m:=re.search(r'\[B300-LOCAL079\] plan window=(\d+) wall_ms=([0-9.]+)',line):plan_wall[int(m[1])]=float(m[2])
    for row in rows:
        row['actual_issued_pairs']=issued.get(row['window'],0);row['actual_plan_wall_ms']=plan_wall.get(row['window'],0 if row['actual_search_steps']==0 else None)
    write_csv(out/'actual-windows.csv',rows)
    if summary.get('start_unix_ns'):
        bounds=commit_bounds(folder/'server.log',summary['start_unix_ns']/1e9)
        write_csv(out/'aero-commit-bounds.csv',[dict(ordinal=b[0],actual_pairs=b[1],cumulative_pairs=b[2],latest_rank_time_lower_s=b[3],latest_rank_time_upper_s=b[4],definitely_timed=bool(b[3]>=0 and b[4]<=summary['duration_s'])) for b in bounds])


def eplb_matched_prefix(events,duration):
    ranks={r:{'start':[],'end':[]} for r in range(8)}
    for event in events:ranks[event['rank']][event['event']].append(event)
    complete=min(min(len(v['start']),len(v['end'])) for v in ranks.values())
    timed=0
    for i in range(complete):
        starts=[v['start'][i]['lower_s_from_first_send'] for v in ranks.values()]
        ends=[v['end'][i]['upper_s_from_first_send'] for v in ranks.values()]
        if all(x is not None for x in starts+ends) and min(starts)>=0 and max(ends)<=duration:timed+=1
    return complete,timed,sum(len(v['start'])>len(v['end']) for v in ranks.values())


def report(root,flow,arm,out):
    private,folder=paths(root,flow,arm);out.mkdir(exist_ok=False,parents=True)
    summary=run.read(folder/'summary.json') if (folder/'summary.json').exists() else {};audit=run.read(folder/'audit.json') if (folder/'audit.json').exists() else {};manifest=run.read(folder/'manifest.json') if (folder/'manifest.json').exists() else {}
    kind='static' if arm in ('static','datafore','moetuner') else ('aero' if arm in ('oneshot','fixed16','fixed32','fixed64','near') else ('eplb' if arm in ('eplbcontig','eplbcontig2','eplballtoall','eplbdiag') else ('identity' if arm=='repeat' else arm)))
    ranks,rank_ok=evidence(folder,kind);rows=[json.loads(x) for x in (folder/'requests.jsonl').open()] if (folder/'requests.jsonl').exists() else []
    ok=bool(summary.get('valid') and summary.get('completed')==manifest.get('workload',{}).get('count') and not summary.get('errors'))
    actual=[r['kv_tokens'] for r in ranks];same=len(actual)==8 and all(x==CAP for x in actual)
    ref=private/'v3-native-one-shot-300-01-16384/identity' if flow=='prover' else paths(root,flow,'identity')[1]
    if arm=='near':ref=private/'v3-local079-prover-moetuner-01'
    refsum=run.read(ref/'summary.json') if (ref/'summary.json').exists() else {};exact=None
    if ok and refsum.get('workload_sha256')==summary.get('workload_sha256'):
        refs=[json.loads(x) for x in (ref/'requests.jsonl').open()];exact=round(len(rows)*client.agreement(rows,refs))
    ttft=sorted(r['ttft_ms'] for r in rows if 'error' not in r and r.get('ttft_ms') is not None)
    start=summary.get('start_unix_ns');duration=summary.get('duration_s');dynamic_rows=[];dynamic_events=timed_dynamic=timed_commits=timed_pairs=dynamic_unfinished=0
    maps={};installs={};static_ranks=set();static_digests={};native_maps={};native_p2p=[];actual_plan_times=[]
    scheduler_variants={};scheduler_configs={};oneshot_freezes={}
    if (folder/'server.log').exists():
        for line in (folder/'server.log').open(errors='replace'):
            rank=engine._RANK.search(line)
            if rank and (m:=re.search(r'\[B300\] variant=(\w+)',line)):
                scheduler_variants[int(rank[1])]=m[1]
            if rank and (m:=re.search(r'\[AERO\] TRACK: window=(\d+) recovery=(\d+) budget=(\d+) min_swaps=(\d+)',line)):
                scheduler_configs[int(rank[1])]=tuple(map(int,m.groups()))
            if m:=re.search(r'\[B300-ONE-SHOT\] freeze rank=(\d+) forward=(\d+) samples=(\d+) pairs=(\d+) at_ns=(\d+)',line):
                oneshot_freezes.setdefault(int(m[1]),[]).append(tuple(map(int,m.groups()[1:])))
            if m:=re.search(r'\[B300-LOCAL079\] plan window=(\d+) wall_ms=([0-9.]+)',line):actual_plan_times.append(float(m[2]))
            if rank and 'init_expert_location from init_by_eplb' in line:static_ranks.add(int(rank[1]))
            if m:=re.search(r'\[B300\] static map verified rank=(\d+) sha=([a-f0-9]{64})',line):static_digests[int(m[1])]=m[2]
            if m:=re.search(r'\[B300-LOCAL079-EPLB\] native-canary-and-map rank=(\d+) sha=([a-f0-9]{64})',line):native_maps.setdefault(int(m[1]),[]).append(m[2])
            if m:=re.search(r'\[B300-LOCAL079-EPLB\] rank=(\d+) p2p_ops=(\d+) packed=(\d+) bytes=(\d+)',line):native_p2p.append(tuple(map(int,m.groups())))
            if m:=re.search(r'\[B300-(?:LOCAL079|ONE-SHOT)\] live map rank=(\d+) digest=([a-f0-9]{64}) changed=(\d+) at_ns=(\d+)',line):maps.setdefault(int(m[1]),[]).append((m[2],int(m[3]),int(m[4])))
            if m:=re.search(r'\[B300-(?:LOCAL079|ONE-SHOT)\] installed rank=(\d+) tensors=(\d+) sent_bytes=(\d+) received_bytes=(\d+) sampled_live_tensors=(\d+)',line):installs.setdefault(int(m[1]),[]).append(tuple(map(int,m.groups()[1:])))
        if start and duration:
            if arm in ('eplb','eplbcontig','eplbcontig2','eplballtoall','eplbdiag'):
                dynamic_rows,_,_=native_eplb_evidence(folder,summary);dynamic_events,timed_dynamic,dynamic_unfinished=eplb_matched_prefix(dynamic_rows,duration)
            if arm in ('aero','oneshot','fixed16','fixed32','fixed64','near'):
                bounds=commit_bounds(folder/'server.log',start/1e9);timed=[c for c in bounds if c[3]>=0 and c[4]<=duration];timed_commits=len(timed);timed_pairs=sum(c[1] for c in timed)
    rank_maps=bool(set(maps)==set(range(8)) and len({tuple(x[0] for x in v) for v in maps.values()})==1)
    sent=sum(x[1] for v in installs.values() for x in v);received=sum(x[2] for v in installs.values() for x in v)
    weight_verified=bool(set(installs)==set(range(8)) and sent==received>0 and all((x[3]==2 if x[0] else x[3]==0) for v in installs.values() for x in v))
    static_map_ok=bool(set(static_digests)==set(range(8)) and len(set(static_digests.values()))==1)
    if arm in ('datafore','moetuner','near'):
        expected=np.asarray(run.read(private/f'v3-local079-{flow}-styles'/f'{arm}.json')['physical_to_logical_map'],dtype='<i4')
        static_map_ok=static_map_ok and set(static_digests.values())=={hashlib.sha256(expected.tobytes()).hexdigest()}
    native_map_ok=bool(set(native_maps)==set(range(8)) and len({tuple(v) for v in native_maps.values()})==1 and all(len(v)==dynamic_events for v in native_maps.values()))
    near_policy_ok=bool(arm=='near' and static_map_ok and audit.get('states',{}).get('QUIET',0)>0 and ((audit.get('migration_outcome')=='policy_noop' and audit.get('commits')==0) or (timed_commits>0 and rank_maps and weight_verified)))
    if near_policy_ok and audit.get('commits')==0:rank_ok=bool(len(ranks)==8 and all(r['issued']==r['committed']==0 for r in ranks))
    real=bool(audit.get('active') and rank_ok and (arm not in ('eplb','eplbcontig','eplbcontig2','eplballtoall','eplbdiag') or timed_dynamic>0) and (arm not in ('aero','oneshot','fixed16','fixed32','fixed64','near') or near_policy_ok or (timed_commits>0 and rank_maps and weight_verified)) and (arm not in ('datafore','moetuner') or static_map_ok) and (arm not in ('eplbcontig','eplbcontig2','eplballtoall') or (native_map_ok and native_p2p)))
    fixed_policy_ok=None
    if arm in ('fixed16','fixed32','fixed64'):
        fixed_policy_ok=bool(scheduler_variants=={rank:arm for rank in range(8)} and
            scheduler_configs=={rank:(int(arm[5:]),8,300,8) for rank in range(8)} and
            set(audit.get('states',{}))=={'FIXED'})
        real=real and fixed_policy_ok
    oneshot_ok=None
    if arm=='oneshot':
        oneshot_ok=bool(set(oneshot_freezes)==set(range(8)) and
            all(len(events)==1 and events[0][1:3]==(16,timed_pairs) for events in oneshot_freezes.values()) and
            timed_commits==audit.get('commits')==audit.get('issued_plans')==audit.get('windows')==1)
        real=real and oneshot_ok
    result=dict(flow=flow,arm=arm,actual_complete=ok,actual_backend_verified=real,actual_same_target_pool=same,actual_pool_values=actual,completed=summary.get('completed'),actual_errors=summary.get('errors'),actual_unsubmitted=summary.get('unsubmitted'),requests_per_s=summary.get('requests_per_s'),duration_s=summary.get('duration_s'),mean_ttft_ms=summary.get('mean_ttft_ms'),p90_ttft_ms=ttft[math.ceil(.9*len(ttft))-1] if ttft else None,output_matches_native=exact,reference_req_s=refsum.get('requests_per_s'),reference_workload_same=refsum.get('workload_sha256')==summary.get('workload_sha256'),sampled_forwards=audit.get('sampled_forwards'),searches=audit.get('searches'),commits=audit.get('commits'),committed_pairs=audit.get('committed_pairs'),migration_host_ms=audit.get('host_ms'),eplb_updates=audit.get('eplb_updates'),actual_all_rank_eplb_events=dynamic_events,actual_timed_eplb_events=timed_dynamic,actual_dynamic_unfinished_ranks=dynamic_unfinished,actual_dynamic_start_ranks=len({r['rank'] for r in dynamic_rows if r['event']=='start'}),actual_dynamic_end_ranks=len({r['rank'] for r in dynamic_rows if r['event']=='end'}),actual_timed_aero_commits=timed_commits,actual_timed_aero_pairs=timed_pairs,actual_map_digest_all_ranks=rank_maps,actual_staged_live_weight_verified=weight_verified,actual_sent_bytes=sent,actual_received_bytes=received,actual_static_init_ranks=len(static_ranks),actual_static_map_all_rank_verified=static_map_ok,actual_native_canary_map_verified=native_map_ok,actual_native_p2p_bytes=sum(x[3] for x in native_p2p),actual_native_packed_ops=sum(x[2] for x in native_p2p),actual_plan_wall_ms=sum(actual_plan_times) if actual_plan_times else (0 if audit.get('searches')==0 else None),actual_native_rebalance_host_s=sum(float(r['reported_duration_s']) for r in dynamic_rows if r['rank']==0 and r['event']=='end' and r['reported_duration_s'] is not None),actual_near_policy_stop_verified=near_policy_ok,actual_aero_states=audit.get('states'),reference_arm='moetuner' if arm=='near' else 'identity')
    if scheduler_configs:
        result['actual_scheduler_configs_by_rank']=scheduler_configs
        result['actual_scheduler_variants_by_rank']=scheduler_variants
        result['actual_fixed_policy_verified']=fixed_policy_ok
    if arm=='oneshot':
        result['actual_oneshot_freeze_verified']=oneshot_ok
        result['actual_oneshot_freezes_by_rank']=oneshot_freezes
    if ok and flow=='dual':
        phase_rows=[];start_book=None
        for phase in (0,1):
            selected=[r for r in rows if r['phase']==phase];sent_at=min(r['start_s'] for r in selected);ends=sorted(r['end_s'] for r in selected);base=0 if phase==0 else sent_at
            if phase==1:start_book=sent_at
            phase_rows.append(dict(phase=phase,domain='prover' if phase==0 else 'book',completed=len(selected),start_s=sent_at,end_s=ends[-1],
                full_phase_req_s=len(selected)/(ends[-1]-base),first_512_req_s=512/(ends[511]-base),remaining_req_s=(len(selected)-512)/(ends[-1]-ends[511])))
        write_csv(out/'phase-metrics.csv',phase_rows)
        if arm in ('aero','oneshot','fixed16','fixed32','fixed64','near') and start:
            bounds=commit_bounds(folder/'server.log',start/1e9)
            write_csv(out/'commit-phase.csv',[dict(ordinal=i,committed_pairs=b[1],lower_s=b[3],upper_s=b[4],phase='before_switch' if b[4]<start_book else ('after_switch' if b[3]>=start_book else 'switch_boundary')) for i,b in enumerate(bounds)])
    if arm in ('aero','oneshot','fixed16','fixed32','fixed64','near') and (folder/'server.log').exists():window_ledger(folder,out,summary)
    run.write(out/'summary.json',result);run.write(out/'manifest.json',manifest);write_csv(out/'rank-evidence.csv',ranks);write_csv(out/'eplb-events.csv',dynamic_rows)
    (out/'provenance.md').write_text('LOCAL-079 actual native-combine V3 service arm. Full client clock and actual pool are reported. Pool mismatch and incomplete or unverified work are retained as diagnostics. No output equality gate for continuation.\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','report'));p.add_argument('--root',type=Path,required=True);p.add_argument('--flow',required=True);p.add_argument('--arm',required=True);p.add_argument('--until');p.add_argument('--out',type=Path);a=p.parse_args();os.umask(0o077)
    def stop(*_):raise TimeoutError('Interrupted arm')
    signal.signal(signal.SIGTERM,stop)
    if a.action=='run':execute(a.root,a.flow,a.arm,run.deadline(a.until))
    else:print(json.dumps(report(a.root,a.flow,a.arm,a.out),indent=2))
