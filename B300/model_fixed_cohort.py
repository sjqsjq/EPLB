"""Native DeepEP fixed-cohort diagnostics; preserve all observed arms and gate timing."""
import argparse
from collections import defaultdict
import csv
import fcntl
import json
import importlib.metadata
import os
import math
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import Request

import client
import dual_output_agreement_audit as agreement
import engine
import modern
import modern_pilot
from v3_dual_canonical import probes, verify_reduction_logs
from models import MODELS as MODEL_SPECS, check_model
from patch_native_rank_reduce import patch as patch_native_rank, enable_native_direct
from patch_moved_layer_trace import patch as patch_moved_trace
import run
from workload import digest

MODELS = ('v3', 'glm53', 'v41flash')
ARMS = ('identity', 'repeat', 'blocked', 'aero')
LOADED_DRIVER_SHA=run.sha(Path(__file__))


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(rows)


def align(private, mid, out):
    reduction = 'native-rank' if mid == 'v3' else 'virtual'
    native = agreement.read(agreement.arm_path(private/f'{mid}-dual-canonical-native-01', mid, 'identity'))
    arms = [agreement.read(agreement.arm_path(private/f'{mid}-dual-{reduction}-audit-01', mid, arm))
            for arm in ('identity', 'repeat', 'aero')]
    if any(any(row[i][0] != native[i][0] for i in native) for row in arms):
        raise ValueError('Previous frozen inputs differ')
    pairs = [('native_identity', native, arms[0]), ('native_repeat', native, arms[1]),
             ('native_aero', native, arms[2]), ('identity_repeat', arms[0], arms[1]),
             ('identity_aero', arms[0], arms[2]), ('repeat_aero', arms[1], arms[2])]
    mismatches = set(); detail = []
    for label, a, b in pairs:
        indices = agreement.disagreement(a, b, native)
        mismatches |= indices
        for i in sorted(indices):
            detail.append(dict(model=mid, comparison=label, domain='prover' if i < 1024 else 'book',
                               index=i, cohort=i//8, prior_exact_batch_available=False))
    # Include every divergent submitted index, its two adjacent eight-request cohorts,
    # and enough contiguous cohorts for planner windows even in a matching domain.
    selected = set()
    for i in mismatches:
        base = i//8
        selected.update(j for j in (base-1, base, base+1) if 0 <= j < 256 and j//128 == base//128)
    for first in (0, 128):
        selected.update(range(first, first+40))
    traces = {i//8 for i in mismatches}
    # Instrument two divergent cohorts per domain; remaining cohorts carry membership hashes.
    traced = set()
    for first in (0, 128):
        traced.update(sorted(j for j in traces if first <= j < first+128)[:2] or [first])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'prior_disagreement.csv', detail)
    config = dict(cohorts=sorted(selected), traced=sorted(traced), previous_mismatch_indices=len(mismatches),
                  previous_exact_membership=False)
    run.write(out/'cohorts.json', config)
    return config


def patch_runtime(root, private, mid, source_override=None, target_override=None):
    legacy = mid == 'v3'
    source = source_override or (private/'v3-native-gather-runtime/python' if legacy else root/'runtime/modern-aero')
    target = target_override or private/f'{mid}-fixed-cohort-runtime-01'
    if (target/'cohort-ready').exists():
        return target
    if target.exists():
        raise FileExistsError('Preserve incomplete overlay')
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))
    package = target/'sglang/srt'
    shutil.copyfile(run.HERE/'model_fixed_cohort_hooks.py', package/'managers/pb_oeplb/cohort_trace.py')
    runner = package/'model_executor/model_runner.py'
    code = runner.read_text(); anchor = '        self.forward_pass_id += 1\n'
    if code.count(anchor) != 1:
        raise ValueError('Unexpected forward anchor')
    code = code.replace(anchor, anchor+'        from sglang.srt.managers.pb_oeplb import cohort_trace\n'
                        '        cohort_trace.begin(self, forward_batch)\n')
    # The module is loaded only in the traced overlay; formal timing uses the original runtime.
    runner.write_text(code); compile(code, str(runner), 'exec')
    topk = package/'layers/moe/topk.py'; code = topk.read_text()
    if legacy:
        anchor = '\n    return StandardTopKOutput(topk_weights, topk_ids, router_logits)'
        hook = ('    from sglang.srt.managers.pb_oeplb import cohort_trace\n'
                '    cohort_trace.route(getattr(expert_location_dispatch_info, "layer_id", None), topk_ids, topk_weights, True)\n')
    else:
        anchor = '    capture_routed_experts_if_allowed(topk_config, layer_id, routed_topk_ids)'
        hook = ('    from sglang.srt.managers.pb_oeplb import cohort_trace\n'
                '    cohort_trace.route(layer_id, routed_topk_ids, topk_weights)\n')
        control = package/'managers/pb_oeplb/modern.py'; src = control.read_text()
        old = '    ctrl = PBOEPLBController(cfg, proxy)'
        if src.count(old) != 1:
            raise ValueError('Unexpected modern control anchor')
        src = src.replace(old, '    if os.getenv("B300_COHORT_BLOCK") == "1":\n        cfg.min_swap_ops = cfg.max_total_ops + 1\n'+old)
        compile(src, str(control), 'exec'); control.write_text(src)
    if code.count(anchor) != 1:
        raise ValueError('Unexpected routing anchor')
    code = code.replace(anchor, hook+anchor); compile(code, str(topk), 'exec'); topk.write_text(code)
    (target/'cohort-ready').touch()
    return target


def install_atomic_cohorts(runtime, mid):
    """Keep a pretokenized, explicitly pinned HTTP cohort in one native scheduler message."""
    path=runtime/'sglang/srt/managers/data_parallel_controller.py'
    source=path.read_text()
    if 'B300_COHORT_ATOMIC' in source:
        # Prior legacy warmup batches without an explicit rank must keep native per-request dispatch.
        if mid=='v3' and "raise ValueError('Diagnostic cohort requires a single explicit DP rank')" in source:
            source=source.replace("            raise ValueError('Diagnostic cohort requires a single explicit DP rank')\n",
                                  '            for req in batch_req:\n                self.dispatching_with_trace(req)\n            return\n')
            compile(source,str(path),'exec');path.write_text(source)
        return
    if mid=='v3':
        anchor='    def init_dispatcher(self):\n'
        method="""    def dispatch_atomic_cohort(self, batch_req):
        ranks = {req.data_parallel_rank for req in batch_req}
        if len(ranks) != 1 or None in ranks:
            for req in batch_req:
                self.dispatching_with_trace(req)
            return
        rank = ranks.pop()
        if not 0 <= rank < len(self.workers):
            raise ValueError('Diagnostic DP rank is out of range')
        self.workers[rank].send_pyobj(batch_req)
        logger.info('[B300_COHORT_ATOMIC] rank=%d requests=%d', rank, len(batch_req))

"""
        source=source.replace('    BlockReqInput,\n','    BatchTokenizedGenerateReqInput,\n    BlockReqInput,\n',1)
        source=source.replace('(TokenizedGenerateReqInput, self.dispatching_with_trace),',
                              '(TokenizedGenerateReqInput, self.dispatching_with_trace),\n                (BatchTokenizedGenerateReqInput, self.dispatch_atomic_cohort),',1)
        if source.count(anchor)!=1:raise ValueError('Unexpected legacy DP controller')
        source=source.replace(anchor,method+anchor)
    else:
        anchor='    def dispatch_batch_generate(self, batch_req: BatchTokenizedGenerateReqInput):\n'
        method="""        ranks = {req.routed_dp_rank for req in batch_req}
        if len(ranks) == 1 and None not in ranks and not any(is_health_check_generate_req(req) for req in batch_req):
            rank = ranks.pop()
            if rank not in self._active_workers or rank in self._draining_slots or self.workers[rank] is None:
                raise DPRoutingUnavailable(f'Diagnostic DP rank {rank} is not active')
            for req in batch_req:
                stats = DPControllerReqTimeStats.new_from_obj(unwrap_from_pickle(req.time_stats))
                stats.set_dp_dispatch_time()
                stats.set_dp_dispatch_finish_time()
                req.time_stats = wrap_as_pickle(stats)
            sock_send(self.workers[rank], batch_req)
            logger.info('[B300_COHORT_ATOMIC] rank=%d requests=%d', rank, len(batch_req))
            return
"""
        if source.count(anchor)!=1:raise ValueError('Unexpected modern DP controller')
        source=source.replace(anchor,anchor+method)
    compile(source,str(path),'exec');path.write_text(source)


def patch_flash_index_trace(runtime):
    srt=runtime/'sglang/srt';helper=srt/'managers/pb_oeplb/flash_index_trace.py'
    shutil.copyfile(run.HERE/'model_flash_index_trace.py',helper)
    shutil.copyfile(run.HERE/'model_fixed_cohort_hooks.py',helper.with_name('cohort_trace.py'))
    path=srt/'layers/attention/dsv4/v41_indexer/selector.py';source=path.read_text()
    if 'flash_index_trace.install(TopKSelector)' not in source:
        source+='\nfrom sglang.srt.managers.pb_oeplb import flash_index_trace\nflash_index_trace.install(TopKSelector)\n'
        compile(source,str(path),'exec');path.write_text(source)


def reconstruction_runtime(private, mid):
    if mid=='v3':
        target=private/'v3-native-rank-exact-runtime-03'
        if not target.exists():shutil.copytree(private/'v3-native-gather-runtime/python',target,ignore=shutil.ignore_patterns('__pycache__'))
        enable_native_direct(target/'sglang',run.HERE/'native_rank_reduce.py')
        return target
    target=private/'modern-native-rank-exact-runtime-01'
    if (target/'native-rank-ready').exists():
        enable_native_direct(target/'sglang',run.HERE/'native_rank_reduce.py')
        return target
    if target.exists():raise FileExistsError('Preserve incomplete modern native-rank port')
    shutil.copytree(private/'modern-virtual-runtime',target,ignore=shutil.ignore_patterns('__pycache__'))
    patch_native_rank(run.HERE/'native_rank_reduce.py',target/'sglang')
    enable_native_direct(target/'sglang',run.HERE/'native_rank_reduce.py')
    (target/'native-rank-ready').touch()
    return target


def server_args(root, mid, arm, port, trace, runtime, reduction='native', flash_deterministic=False):
    model = (root/'models'/mid).resolve()
    active = arm in ('blocked', 'aero')
    if mid == 'v3':
        os.environ['B300_STAGING_MIB'] = '6144'
        cmd, flags = engine.build(str(model), 'aero' if active else 'eplb' if arm == 'eplb' else 'identity', 8, port, mid)
        if arm == 'blocked':
            cmd[cmd.index('--pb-oeplb-min-swap-ops')+1] = '301'
        flags['AERO_VERIFY_MIGRATION_BYTES'] = str(int(arm == 'aero' and trace))
    else:
        cmd = modern_pilot.command(mid, model, port)
        flags = modern_pilot.flags('diagnostic' if arm == 'aero' and trace else 'aero' if active else 'identity', mid)
        flags['B300_COHORT_BLOCK'] = str(int(arm == 'blocked'))
        if mid=='v41flash' and flash_deterministic:
            cmd+=['--dsa-topk-backend','flashinfer']
            flags.update(SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC='1',SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK='small')
    flags.update(PYTHONPATH=str(runtime), AERO_CANONICAL_MOE_SUM='0', AERO_VIRTUAL_RANK_SUM='0',
                 AERO_NATIVE_RANK_REDUCE='0', AERO_VERIFY_NATIVE_RANK='0')
    if reduction=='native-rank' and arm in ('repeat','blocked','aero'):
        flags.update(AERO_CANONICAL_MOE_SUM='1',AERO_VIRTUAL_RANK_SUM='1',AERO_NATIVE_RANK_REDUCE='1',
                     AERO_VERIFY_NATIVE_RANK=str(int(trace)))
    return model, cmd, flags


def fixed_requests(url, stream, config, dest, mid, pinned, session):
    jobs, _ = client.prepare(stream)
    opener = run.build_opener(run.ProxyHandler({}))
    results = []
    origin=time.perf_counter();run.write(dest/'client-clock.json',dict(origin_epoch_ns=time.time_ns()))
    for cohort in config['cohorts']:
        indices = range(cohort*8, cohort*8+8)
        payload = [json.loads(jobs[i][1])['input_ids'] for i in indices]
        marker = ('trace-' if cohort in config['traced'] else 'batch-') + str(cohort)
        (dest/'cohort').write_text(marker)
        body = dict(input_ids=payload, sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True), stream=False)
        need_top2=mid=='glm53' and session in ('03','04') and cohort in (8,9,10)
        if need_top2:body.update(return_logprob=True,top_logprobs_num=2)
        if pinned:
            # Explicit native DP routing prevents rank rotation from changing the same cohort.
            body['data_parallel_rank' if mid=='v3' else 'routed_dp_rank'] = cohort % 8
        req = Request(url+'/generate', json.dumps(body).encode(), {'Content-Type':'application/json'})
        begin = time.perf_counter()-origin
        with opener.open(req, timeout=120) as response:
            outputs = json.load(response)
        finished=time.perf_counter()-origin
        if not isinstance(outputs, list) or len(outputs) != len(payload):
            raise ValueError('Unexpected batch response')
        for index, output in zip(indices, outputs):
            ids = output['output_ids']; meta = output['meta_info']
            if not client.token_ids(ids) or len(ids) != 1 or meta['prompt_tokens'] != 1024:
                raise ValueError('Incomplete cohort output')
            record=dict(index=index,cohort=cohort,input_sha256=jobs[index][0]['input_sha256'],
                        output_sha256=digest(ids),duration_s=finished-begin,start_s=begin,end_s=finished)
            if need_top2:
                top=meta.get('output_top_logprobs')
                if not top or len(top[0])<2:raise ValueError('Missing actual top-2 output probabilities')
                record['top2_logprobs']=[float(top[0][i][0]) for i in range(2)]
            results.append(record)
        run.write(dest/'outputs.json', results)
    (dest/'cohort').unlink(missing_ok=True)
    return results


def one_arm(args, folder, runtime, arm, config, stream, end, operand_layer=None, extra_flags=None):
    dest = folder/arm
    if dest.exists():
        raise FileExistsError('Preserve previous arm')
    dest.mkdir()
    model, cmd, flags = server_args(args.root, args.model, arm, args.port, True, runtime,args.reduction,args.flash_deterministic)
    if args.pinned:
        cmd += ['--disable-overlap-schedule','--enable-tokenizer-batch-encode']
        if '--chunked-prefill-size' in cmd:
            cmd[cmd.index('--chunked-prefill-size')+1]='65536'
        else:
            cmd += ['--chunked-prefill-size','65536']
    flags['B300_COHORT_TRACE'] = str(dest)
    if args.model=='glm53' and args.session in ('03','04') and arm in ('aero','reference'):
        flags['B300_MOVED_OPERANDS']='1'
        if args.session=='04' and arm=='aero':flags['B300_COHORT_ONE_PAIR']='1'
        if operand_layer is not None:flags['B300_COHORT_OPERAND_LAYER']=str(operand_layer)
    if extra_flags:
        flags.update(extra_flags)
    run.write(dest/'launch.json', dict(argv=cmd, flags=flags, pinned_dp=args.pinned, reduction=args.reduction,
                                       driver_sha256=LOADED_DRIVER_SHA))
    run.event(folder, 'starting', trial=arm)
    url = f'http://127.0.0.1:{args.port}'
    with (dest/'server.log').open('wb') as log:
        proc = subprocess.Popen(cmd, env=dict(os.environ, **flags), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            limit = min(end-2700, time.time()+600)
            if args.model == 'v3':
                run.ready(proc, url, model, dest/'server.log', limit)
            else:
                modern.ready(proc, url, model, limit, dest/'server.log')
            run.event(folder, 'measuring', trial=arm)
            fixed_requests(url, stream, config, dest, args.model, args.pinned,args.session)
        finally:
            run.stop(proc)
            run.write(dest/'audit.json', engine.audit(dest/'server.log', 'aero' if arm in ('blocked','aero') else 'identity'))
    run.write(dest/'done.json', dict(completed=True))
    run.event(folder, 'done', trial=arm)


def traces(path):
    batches = defaultdict(list); routes = {}; layers = {}; global_batches=defaultdict(dict)
    for rank in range(8):
        file = path/f'rank-{rank}.jsonl'
        if not file.exists():
            continue
        for row in map(json.loads, file.open()):
            key = (rank, row['cohort'])
            if row['kind'] == 'batch':
                entry=(row['mode'], row['tokens'], row['input_sha256'], tuple(row['lengths']))
                batches[key].append(entry)
                global_batches[(row['cohort'],row['forward'])][rank]=entry+(row.get('is_extend',row['mode']=='1'),)
            elif row['kind'] == 'route':
                routes[key+(row['forward'],row['layer'])] = (row['route_sha256'],row['weight_sha256'],row['physical_sha256'])
            elif row['kind']=='layer':
                layers[key+(row['forward'],row['layer'])] = (row['sha256'],row.get('sample'))
    global_membership=defaultdict(list); forward_ids=defaultdict(list)
    for (cohort,fid),ranks in sorted(global_batches.items()):
        # An all-idle event does not contain a prefill cohort. Preserve every rank in nonempty global events.
        if any(entry[1] and entry[-1] for entry in ranks.values()):
            global_membership[cohort].append(tuple(ranks.get(rank) for rank in range(8)))
            forward_ids[cohort].append(fid)
    return batches, routes, layers, global_membership, forward_ids


def index_topk_rows(path):
    data=defaultdict(list)
    for rank in range(8):
        file=path/f'rank-{rank}.jsonl'
        if not file.exists():continue
        for row in map(json.loads,file.open()):
            if row['kind']=='index_topk':data[(rank,row['cohort'])].append(row)
    return data


def report(folder, out, only_arm=None):
    out.mkdir(parents=True, exist_ok=True)
    base = folder/'identity'; rows = []; trace_rows = []; rank_rows=[];cohort_rows=[];index_rows=[]
    for arm in ARMS:
        if only_arm is not None and arm != only_arm:
            continue
        path = folder/arm
        if not path.exists():
            continue
        data = run.read(path/'outputs.json') if (path/'outputs.json').exists() else []
        ref = run.read(base/'outputs.json') if (base/'outputs.json').exists() else []
        audit = run.read(path/'audit.json') if (path/'audit.json').exists() else {}
        complete = (path/'done.json').exists()
        counts = sum(a['index']==b['index'] and a['input_sha256']==b['input_sha256'] and a['output_sha256']==b['output_sha256'] for a,b in zip(data,ref))
        bt,rt,lt,gt,ft = traces(path); bb,rb,lb,gb,fb = traces(base)
        keys = set(bt)|set(bb); common=set(bt)&set(bb)
        rank_same = sum(bt[k]==bb[k] for k in common)
        equal_cohorts={cohort for cohort in gt.keys()&gb.keys() if gt[cohort]==gb[cohort] and all(all(entry is not None for entry in step) for step in gt[cohort])}
        it,ib=index_topk_rows(path),index_topk_rows(base)
        for key in sorted(it.keys()|ib.keys()):
            if key[1] not in equal_cohorts:continue
            a,b=it.get(key,[]),ib.get(key,[])
            for k,(x,y) in enumerate(zip(a,b)):
                index_rows.append(dict(arm=arm,rank=key[0],cohort=key[1],call=k,method=x['method'],
                                       same_call=x['method']==y['method'],same_score_and_index_inputs=x['inputs']==y['inputs'],
                                       same_effective_scores=x.get('effective_score_sha256')==y.get('effective_score_sha256'),
                                       effective_score_elements=x.get('valid_score_elements'),
                                       same_valid_lengths=x['inputs'][1:2]==y['inputs'][1:2] if len(x['inputs'])>1 and len(y['inputs'])>1 else '',
                                       same_auxiliary_index_inputs=x['inputs'][2:]==y['inputs'][2:],
                                       same_ordered_selection=x['ordered']==y['ordered'],same_selection_set=x['sorted']==y['sorted'],
                                       selection_outputs=len(x['ordered']),ordered_matching_outputs=sum(u==v for u,v in zip(x['ordered'],y['ordered'])),
                                       set_matching_outputs=sum(u==v for u,v in zip(x['sorted'],y['sorted'])),
                                       actual_calls=len(a),reference_calls=len(b)))
        # Compare trace only if actual forward membership is identical; use within-cohort order rather than global forward id.
        for k in sorted(common):
            if k[1] not in equal_cohorts or not k[1].startswith('trace-'):
                continue
            def normalize(table, fids):
                ids={v:i for i,v in enumerate(fids[k[1]])}
                return {(ids[key[2]],key[3]):value for key,value in table.items() if key[:2]==k and key[2] in ids}
            a,b=normalize(lt,ft),normalize(lb,fb); ar,br=normalize(rt,ft),normalize(rb,fb)
            diff=sorted(x for x in a.keys()&b.keys() if a[x][0]!=b[x][0]); rd=sorted(x for x in ar.keys()&br.keys() if ar[x][:2]!=br[x][:2])
            delta=[]
            if diff and a[diff[0]][1] is not None and b[diff[0]][1] is not None:
                x,y=a[diff[0]][1],b[diff[0]][1]
                if len(x)==len(y):delta=[abs(u-v) for u,v in zip(x,y)]
            trace_rows.append(dict(arm=arm,rank=k[0],cohort=k[1],compared_layers=len(a.keys()&b.keys()),
                                   first_activation_difference=str(diff[0]) if diff else '',
                                   first_activation_sample_elements=len(delta), first_activation_sample_different=sum(v!=0 for v in delta),
                                   first_activation_sample_max_absdiff=max(delta) if delta else '', compared_routes=len(ar.keys()&br.keys()),
                                   first_logical_route_or_weight_difference=str(rd[0]) if rd else ''))
        expected_by_index={r['index']:r for r in ref}
        exact_members=[r for r in data if f"trace-{r['cohort']}" in equal_cohorts or f"batch-{r['cohort']}" in equal_cohorts]
        exact_matching=sum((r['input_sha256'],r['output_sha256'])==(expected_by_index[r['index']]['input_sha256'],expected_by_index[r['index']]['output_sha256']) for r in exact_members if r['index'] in expected_by_index)
        atomic_count=0; rank_evidence={rank:[[],[],0,0,0,0,0,0] for rank in range(8)};cohort_events=defaultdict(lambda:[0,0,0,0])
        configured=run.read(folder/'cohorts.json')['cohorts']
        if (path/'server.log').exists():
            for line in (path/'server.log').open(errors='replace'):
                atomic_count+=int('[B300_COHORT_ATOMIC]' in line)
                if match:=engine._RANK.search(line):
                    evidence=rank_evidence[int(match[1])]
                    if issue:=engine._ISSUE.search(line):evidence[0].append(int(issue[2]))
                    if commit:=engine._COMMIT.search(line):evidence[1].append(int(commit[1]))
                    evidence[2]+=int('IPC byte audit passed' in line)
                    evidence[3]+=int('published mapping audit passed' in line)
                    if 'IPC byte audit passed' in line and (m:=re.search(r'tensors=(\d+)',line)):
                        evidence[4]+=int(m[1])
                    evidence[5]+=int('modern weights verified' in line)
                    evidence[6]+=int('post-commit physical routes verified' in line)
                    evidence[7]+=int('original placement restored' in line)
                    if int(match[1])==0 and 0<atomic_count<=len(configured):
                        event=cohort_events[configured[atomic_count-1]]
                        event[0]+=int(bool(engine._ISSUE.search(line)))
                        event[1]+=int(bool(engine._COMMIT.search(line)))
                        event[2]+=int('post-commit physical routes verified' in line)
                        event[3]+=int('original placement restored' in line)
            for rank,(issues,commits,byte,map_count,tensors,weights,hits,restored) in rank_evidence.items():
                rank_rows.append(dict(arm=arm,rank=rank,issued_transactions=len(issues),committed_transactions=len(commits),
                                      issued_pairs=sum(issues),committed_pairs=sum(commits),ordered_counts_equal=issues==commits,
                                      byte_audits=byte,map_audits=map_count,byte_audited_tensors=tensors,
                                      modern_weight_checks=weights,moved_route_hits=hits,restored_maps=restored))
        by_cohort=defaultdict(list)
        for rec in data:by_cohort[rec['cohort']].append(rec)
        for cohort,records in sorted(by_cohort.items()):
            cohort_same=sum(r['index'] in expected_by_index and r['output_sha256']==expected_by_index[r['index']]['output_sha256'] for r in records)
            actual=cohort_events[cohort] if atomic_count==len(configured) else ['', '', '', '']
            end_s=records[-1].get('end_s');ref_end=expected_by_index.get(records[-1]['index'],{}).get('end_s')
            cohort_rows.append(dict(arm=arm,cohort=cohort,outputs=len(records),matching_identity=cohort_same,
                                    actual_elapsed_from_first_send_s=end_s,
                                    identity_elapsed_from_first_send_s=ref_end,
                                    elapsed_delta_ms=1000*(end_s-ref_end) if end_s is not None and ref_end is not None else '',
                                    identical_global_membership=f'trace-{cohort}' in equal_cohorts or f'batch-{cohort}' in equal_cohorts,
                                    ep0_issues_between_atomic_markers=actual[0],ep0_commits_between_atomic_markers=actual[1],
                                    moved_route_hit_between_markers=actual[2],restoration_between_markers=actual[3]))
        rows.append(dict(arm=arm, complete=complete, outputs=len(data), matching_identity=counts, atomic_batches=atomic_count,
                         identical_rank_cohort_membership=rank_same, observed_rank_cohort_membership=len(keys),
                         identical_global_cohorts=len(equal_cohorts), observed_global_cohorts=len(gt.keys()|gb.keys()),
                         identical_global_cohort_outputs=len(exact_members), matching_identical_global_cohort_outputs=exact_matching,
                         commits=audit.get('commits'), committed_pairs=audit.get('committed_pairs'),
                         sampled_forwards=audit.get('sampled_forwards'), searches=audit.get('searches'),
                         issued_pairs=audit.get('issued_pairs'), staging_skips=audit.get('staging_skips'),
                         actual_windows=audit.get('windows'),candidate_checks=audit.get('candidate_checks'),planned_pairs=audit.get('planned_pairs'),
                         actual_stage_commit_host_ms=audit.get('host_ms'),generic_migration_outcome=audit.get('migration_outcome'),
                         generic_audit_warnings='; '.join(audit.get('warnings',[]))))
    write_csv(out/'summary.csv', rows); write_csv(out/'trace_comparison.csv',trace_rows); write_csv(out/'migration-ranks.csv',rank_rows); write_csv(out/'cohort-observations.csv',cohort_rows);write_csv(out/'flash-index-topk.csv',index_rows)
    if (folder/'manifest.json').exists():
        shutil.copyfile(folder/'manifest.json',out/'manifest.json')
    if (folder/'cohorts.json').exists():
        shutil.copyfile(folder/'cohorts.json',out/'cohorts.json')
    if (folder/'prior_disagreement.csv').exists():
        shutil.copyfile(folder/'prior_disagreement.csv',out/'prior_disagreement.csv')
    for name in ('resume-source.json','gate.json','formal-summary.csv','formal-provenance.md','moved-layer-report.json','formal-commit-progress.csv','formal-commit-progress-gap.md'):
        if (folder/name).exists():shutil.copyfile(folder/name,out/name)
    for name in ('prover-static','book-static'):
        if (folder/name/'static-profile.json').exists():shutil.copyfile(folder/name/'static-profile.json',out/f'{name}-profile.json')
    if (folder/'aero/done.json').exists() and only_arm is None:
        from model_commit_progress import fixed_report
        try:
            _,gaps=fixed_report(folder,out/'fixed-commit-progress.csv')
        except ValueError as exc:gaps=[str(exc)]
        (out/'fixed-commit-progress-notes.md').write_text('Actual same-first-send elapsed times for recorded fixed cohort diagnostics, including diagnostic tracing and byte-check overhead. Latest-rank second bounds apply to each complete transaction; no unobserved timing is inferred.\n'+'\n'.join(gaps)+'\n')
    (out/'provenance.md').write_text('Native DeepEP eight-request HTTP cohorts with a drain between cohorts, selected from actual prior mismatches and adjacent input indices. Prior exact scheduler membership is unavailable. The pinned diagnostic uses explicit DP rank, one native batched scheduler message, disabled overlap and a larger diagnostic prefill chunk; the unpinned first V3 experiment retains its original configuration. Forward membership is observed via per-rank input tensor digests and sequence lengths; matching HTTP cohorts alone cannot establish identical scheduling. Trace compares activation and logical routing hashes only for identical full eight-rank nonempty global forward sequences; rank-local membership is reported independently, unmatched and missing traces remain gaps. All raw hashes and tensors stay private. For atomic cohorts the EP0 issue/commit, moved-route hit and restoration markers are attributed to intervals between successive recorded atomic messages; whole-rank transaction counts are independently exported. Byte audit is enabled for the migrating diagnostic arm. Modern one-pair mode, when enabled in the frozen runtime, performs one swap and inverse after a real moved expert is hit; full-policy traced runs may issue multiple swaps, as shown by rank transaction evidence. Diagnostic instrumentation and server startup are excluded from any formal timing claim.\n')
    return rows


def diagnostic_gate(folder, rows, config, mid, reduction):
    if len(rows) != len(ARMS):
        return False
    expected = len(config['cohorts'])*8
    if any(not r['complete'] or r['outputs'] != expected or r['matching_identity'] != expected
           or r['identical_global_cohorts'] != len(config['cohorts'])
           or r['observed_global_cohorts'] != len(config['cohorts']) for r in rows):
        return False
    if (any(r['commits'] for r in rows[:-1]) or not rows[-1]['commits'] or not rows[-1]['sampled_forwards']
            or not rows[-1]['searches'] or not rows[-2]['sampled_forwards'] or not rows[-2]['searches']):
        return False
    if run.read(folder/'identity/launch.json').get('pinned_dp') and any(r['atomic_batches']!=len(config['cohorts']) for r in rows):
        return False
    if reduction=='native-rank':
        spec=MODEL_SPECS[mid]
        try:
            for arm in ('repeat','blocked','aero'):
                verify_reduction_logs(folder/arm,range(spec.dense_layers,spec.layers),True,True)
        except ValueError:
            return False
    # Every rank must have matching real issue/commit sequences and matching byte/map audits.
    log = (folder/'aero/server.log').read_text(errors='replace')
    for rank in range(8):
        lines = [line for line in log.splitlines() if (m:=engine._RANK.search(line)) and int(m[1])==rank]
        issued = [int(m[2]) for line in lines if (m:=engine._ISSUE.search(line))]
        committed = [int(m[1]) for line in lines if (m:=engine._COMMIT.search(line))]
        if (not issued or issued != committed or sum('IPC byte audit passed' in line for line in lines)!=len(committed)
                or sum('published mapping audit passed' in line for line in lines)!=len(committed)):
            return False
        if mid=='glm53' and folder.name.endswith('-04'):
            if issued!=[1,1] or not any('original placement restored' in line for line in lines) or not any('post-commit physical routes verified' in line for line in lines):
                return False
    return True


def prepare_formal(root, private, mid):
    folder = private/f'{mid}-fixed-formal-input-01';folder.mkdir(exist_ok=True)
    for domain in ('prover','book'):
        path=folder/f'{domain}-4096-1024-1.jsonl'; checksum=path.with_suffix('.sha256')
        if not path.exists():
            with path.with_suffix('.metadata.json').open('w') as log:
                subprocess.run([sys.executable,str(run.HERE/'workload.py'),'--model',str((root/'models'/mid).resolve()),
                                '--scenario',domain,'--count','4096','--input-len','1024','--output-len','1','--out',str(path)],
                               stdout=log,check=True,timeout=600)
            checksum.write_text(run.sha(path))
        if not checksum.exists() or checksum.read_text().strip()!=run.sha(path):
            raise ValueError('Frozen official input checksum mismatch')
        client.prepare(path)
    return folder


def formal_arm(args, folder, domain, arm, stream, end):
    dest=folder/f'{domain}-{arm}';dest.mkdir()
    private=(args.root/'private').resolve()
    runtime=(reconstruction_runtime(private,args.model) if args.reduction=='native-rank' else
             private/'v3-native-gather-runtime/python' if args.model=='v3' else args.root/'runtime/modern-aero')
    model,cmd,flags=server_args(args.root,args.model,arm,args.port,False,runtime,args.reduction,args.flash_deterministic)
    if arm=='static':
        independent=private/f'{args.model}-independent-calibration-01'/f'{domain}-profile.json'
        if not independent.is_file():
            raise RuntimeError('Independent disjoint calibration is not yet available')
        profile=independent;metadata=run.read(independent.with_suffix('.metadata.json'))
        if metadata.get('disjoint_from_test') is not True or metadata.get('profile_sha256')!=run.sha(profile):
            raise RuntimeError('Independent calibration disjointness or digest proof missing')
        if '--ep-num-redundant-experts' in cmd:cmd[cmd.index('--ep-num-redundant-experts')+1]='16'
        else:cmd+=['--ep-num-redundant-experts','16']
        cmd+=['--init-expert-location',str(profile)]
        run.write(dest/'static-profile.json',metadata)
    if args.model!='v3' and arm=='eplb':
        cmd += ['--enable-eplb','--ep-num-redundant-experts','16','--eplb-rebalance-num-iterations','100',
                '--expert-distribution-recorder-buffer-size','32']
    run.write(dest/'launch.json',dict(argv=cmd,flags=flags,workload_sha256=client.prepare(stream)[1]['workload_sha256']))
    run.event(folder,'starting',trial=f'{domain}-{arm}')
    url=f'http://127.0.0.1:{args.port}'
    with (dest/'server.log').open('wb') as log:
        proc=subprocess.Popen(cmd,env=dict(os.environ,**flags),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            limit=min(end-2700,time.time()+600)
            if args.model=='v3':run.ready(proc,url,model,dest/'server.log',limit)
            else:modern.ready(proc,url,model,limit,dest/'server.log')
            run.event(folder,'measuring',trial=f'{domain}-{arm}')
            cmd=[sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                 '--concurrency','128','--probes','4','--out',str(dest)]
            if arm!='identity':cmd+=['--reference',str(folder/f'{domain}-identity')]
            with (dest/'client.log').open('w') as fp:
                subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=min(1200,end-2700-time.time()))
        finally:
            run.stop(proc)
            run.write(dest/'audit.json',engine.audit(dest/'server.log','identity' if arm=='repeat' else arm))
    run.write(dest/'done.json',dict(completed=True))
    run.event(folder,'done',trial=f'{domain}-{arm}')


def formal_report(folder):
    rows=[]
    for domain in ('prover','book'):
        for arm in ('identity','repeat','aero','static','eplb'):
            path=folder/f'{domain}-{arm}'
            if not path.exists():continue
            summary=run.read(path/'summary.json') if (path/'summary.json').exists() else {}
            audit=run.read(path/'audit.json') if (path/'audit.json').exists() else {}
            completed=(path/'done.json').exists() and summary.get('valid') and summary.get('completed')==4096
            exact=bool(completed and (arm=='identity' or (summary.get('reference_match_rate')==1 and probes(path)==probes(folder/f'{domain}-identity') and probes(path) is not None)))
            migration=bool(audit.get('commits',0)>0 and audit.get('issued_pairs')==audit.get('committed_pairs') and not audit.get('staging_skips'))
            paired=exact and (arm!='aero' or migration) and (arm!='eplb' or bool(audit.get('eplb_updates')))
            if arm=='aero' and paired:
                log=(path/'server.log').read_text(errors='replace')
                for rank in range(8):
                    issues=[int(m[2]) for line in log.splitlines() if (rank_match:=engine._RANK.search(line)) and int(rank_match[1])==rank and (m:=engine._ISSUE.search(line))]
                    commits=[int(m[1]) for line in log.splitlines() if (rank_match:=engine._RANK.search(line)) and int(rank_match[1])==rank and (m:=engine._COMMIT.search(line))]
                    if not issues or issues!=commits or sum(commits)!=audit['committed_pairs']:paired=False
            timed_commits=[]
            if arm=='aero' and completed and migration:
                from model_commit_progress import commit_bounds
                try:
                    events=commit_bounds(path/'server.log',summary['start_unix_ns']/1e9)
                    timed_commits=[event for event in events if event[3] is not None and event[3]>=0 and event[4]<=summary['duration_s']]
                except ValueError:
                    timed_commits=[]
                paired=paired and bool(timed_commits)
            requests=sorted(r['ttft_ms'] for r in map(json.loads,(path/'requests.jsonl').open()) if 'error' not in r) if completed else []
            rows.append(dict(domain=domain,arm=arm,completed=summary.get('completed'),exact=exact,actual_migration=migration,definitely_timed_commits=len(timed_commits),
                             definitely_timed_pairs=sum(event[1] for event in timed_commits),observed_requests_per_s=summary.get('requests_per_s'),observed_mean_ttft_ms=summary.get('mean_ttft_ms'),
                             observed_p90_ttft_ms=requests[math.ceil(.9*len(requests))-1] if requests else '',
                             validated_requests_per_s=summary.get('requests_per_s') if paired else '',
                             commits=audit.get('commits'),committed_pairs=audit.get('committed_pairs'),eplb_updates=audit.get('eplb_updates'),
                             route_samples=audit.get('sampled_forwards'),planner_searches=audit.get('searches'),candidate_checks=audit.get('candidate_checks'),
                             actual_stage_commit_host_ms=audit.get('host_ms'),staging_skips=audit.get('staging_skips')))
    write_csv(folder/'formal-summary.csv',rows)
    from model_commit_progress import report as commit_report
    try:commit_report(folder,folder/'formal-commit-progress.csv')
    except ValueError as exc:
        (folder/'formal-commit-progress-gap.md').write_text(str(exc)+'\n')
    (folder/'formal-provenance.md').write_text('Independent original native paths and any specified native-rank reconstructed path; frozen single-domain 4096×1024/1 C128 EP8. Observed rates are directly timed without diagnostic hooks. Validated AERO rates require complete exact native ordered outputs and serial probes, actual matched per-rank issue/commit counts and no staging skip. Static uses the separately recorded native calibration profile with 16 redundant experts; dynamic EPLB must exhibit a real update. Unvalidated observations remain visible. If present, formal-commit-progress compares actual sorted kth completions from each arm’s own first send using the latest rank’s one-second log bounds; intervals with no definitely observed positions remain gaps and imply no causal attribution. Model revision, runtime source hashes and the diagnostic gate are recorded in the session manifest.\n')


def formal(args, folder, private, end):
    streams=prepare_formal(args.root,private,args.model)
    domains=('book',) if args.model=='v41flash' and args.session=='08' else ('prover','book')
    for domain in domains:
        arms=('identity','repeat','aero') if args.model=='v41flash' and args.session=='08' else ('identity','repeat','aero','eplb','static')
        for arm in arms:
            if end-time.time()<8100 or not current_local(private,args.expected_local):return
            if (folder/f'{domain}-{arm}'/'done.json').exists():continue
            if (folder/f'{domain}-{arm}').exists():continue
            if domain=='book' and arm=='eplb' and (folder/'prover-eplb/stall-isolated.json').exists():
                run.write(folder/'book-eplb-deferred.json',dict(reason='Same native dynamic EPLB stalled for ten minutes in Prover; preserve machine budget',source='prover-eplb/stall-isolated.json'))
                run.event(folder,'deferred',trial=f'{domain}-{arm}')
                continue
            try:
                if arm=='static' and not (private/f'{args.model}-independent-calibration-01'/f'{domain}-profile.json').exists():
                    from model_calibration_capture import capture
                    capture(args.root,args.model,end,args.port+10)
                formal_arm(args,folder,domain,arm,streams/f'{domain}-4096-1024-1.jsonl',end)
            except Exception as exc:
                run.event(folder,'failed',trial=f'{domain}-{arm}',error=type(exc).__name__)
                print(domain,arm,type(exc).__name__,str(exc),flush=True)
                if arm=='identity':break
            finally:
                formal_report(folder)


def current_local(private, expected):
    """Read before a new service arm; never interrupt an arm already measuring."""
    subprocess.run([sys.executable,str(private/'hourly.py'),'--once'],cwd=run.ROOT,check=True,timeout=60)
    text=subprocess.check_output(['git','show','origin/B300:B300/COMMUNICATION.md'],cwd=run.ROOT,text=True)
    latest=[line for line in text.splitlines() if line.startswith('## LOCAL-')][-1]
    return latest.startswith(f'## {expected} ')


def alarm_timeout(*_):
    raise TimeoutError("Fixed-cohort arm time limit")


def add_previous_mismatch_traces(private, mid, config):
    # Select actual globally aligned native/AERO failures from earlier diagnostics,
    # then the adjacent submitted cohorts. Do not select by future corrected outputs.
    targets=set(config['traced'])
    for session in ('01','02','04','05'):
        folder=private/f'{mid}-fixed-cohort-{session}'
        if not (folder/'aero/done.json').exists():continue
        base=run.read(folder/'identity/outputs.json');actual=run.read(folder/'aero/outputs.json')
        _,_,_,gb,_=traces(folder/'identity');_,_,_,ga,_=traces(folder/'aero')
        equal={cohort for cohort in ga.keys()&gb.keys() if ga[cohort]==gb[cohort] and all(all(entry is not None for entry in step) for step in ga[cohort])}
        divergent=sorted({r['cohort'] for r,b in zip(actual,base) if r['output_sha256']!=b['output_sha256']
                          and (f'trace-{r["cohort"]}' in equal or f'batch-{r["cohort"]}' in equal)})
        for cohort in divergent[:4]:
            targets.update(c for c in (cohort-1,cohort,cohort+1) if c in config['cohorts'])
    config['traced']=sorted(targets)
    return config


def formal_domains_valid(folder):
    file=folder/'formal-summary.csv'
    if not file.is_file():return False
    with file.open() as fp:
        domains={r['domain'] for r in csv.DictReader(fp) if r['arm']=='aero' and r.get('validated_requests_per_s')}
    return domains=={'prover','book'}


def execute(args):
    private=(args.root/'private').resolve(); end=run.deadline(args.until)
    if args.model=='v3' and args.session=='03' and not (private/'v3-fixed-cohort-04/gate.json').exists():
        retry=argparse.Namespace(**vars(args));retry.session='04';retry.reduction='native'
        execute(retry)
        if not current_local(private,args.expected_local) or formal_domains_valid(private/'v3-fixed-cohort-04'):return
    if args.model=='v41flash' and args.session=='03':
        for session in ('06','05'):
            trial=private/f'v41flash-fixed-cohort-{session}'
            if not (trial/'gate.json').exists():
                retry=argparse.Namespace(**vars(args));retry.session=session;retry.reduction='native';retry.flash_deterministic=session=='05'
                execute(retry)
            if not current_local(private,args.expected_local):return
        if formal_domains_valid(private/'v41flash-fixed-cohort-05'):return
        stable=private/'v41flash-fixed-cohort-05/report/summary.csv'
        rows=list(csv.DictReader(stable.open())) if stable.exists() else []
        repeat=next((r for r in rows if r['arm']=='repeat'),None)
        if repeat is None or repeat['complete']!='True' or repeat['outputs']!=repeat['matching_identity']:
            reason='Native alternate top-k baseline did not complete' if repeat is None or repeat['complete']!='True' else 'Native alternate top-k baseline is not exactly repeatable'
            run.write(private/'v41flash-rank-exact-deferred-03.json',dict(reason=reason))
            return
        args.flash_deterministic=True
    folder=private/f'{args.model}-fixed-cohort-{args.session}'
    folder.mkdir(exist_ok=True)
    config_path=folder/'cohorts.json'
    if config_path.exists():
        config=run.read(config_path)
    else:
        config=align(private,args.model,folder)
        if args.session!='01':
            config=add_previous_mismatch_traces(private,args.model,config)
            if args.model=='glm53' and args.session=='04':
                # Repeat only the original contiguous first planner window and the moved-hit context.
                config['cohorts']=[c for c in config['cohorts'] if 0<=c<16]
                config['traced']=[c for c in (0,8,9,10) if c in config['cohorts']]
            if args.model=='v41flash' and args.session=='08':
                # Test full-policy rank reconstruction on a bounded contiguous two-domain subset.
                config['cohorts']=[c for c in config['cohorts'] if 0<=c<16 or 128<=c<152]
                config['traced']=[c for c in (0,1,128,129,130,131,132,133,135,142) if c in config['cohorts']]
            if args.model=='v41flash' and args.session in ('02','06'):
                selected={c for center in (0,129,131) for c in (center-1,center,center+1) if c in config['cohorts']}
                selected.update(c for c in (133,135,142) if c in config['cohorts'])
                config['cohorts']=config['traced']=sorted(selected)
            run.write(config_path,config)
    resuming=(folder/'manifest.json').exists()
    if resuming:
        # On handoff never rewrite any previously measured runtime file.
        if args.reduction=='native-rank':runtime=private/f'{args.model}-rank-exact-cohort-runtime-{args.session}'
        elif args.model=='v3' and args.pinned:runtime=private/f'v3-fixed-cohort-pinned-runtime-{args.session}'
        elif args.model=='v41flash' and args.session in ('02','05','06','07'):runtime=private/f'v41flash-fixed-cohort-runtime-{args.session}'
        else:runtime=private/f'{args.model}-fixed-cohort-runtime-01'
        if not runtime.is_dir():raise FileNotFoundError('Missing frozen runtime on handoff')
    else:
        if args.reduction=='native-rank':
            runtime=patch_runtime(args.root,private,args.model,reconstruction_runtime(private,args.model),
                                  private/f'{args.model}-rank-exact-cohort-runtime-{args.session}')
            enable_native_direct(runtime/'sglang',run.HERE/'native_rank_reduce.py')
            if args.model=='glm53':
                patch_moved_trace(runtime,run.HERE)
                if args.session=='04':
                    control=runtime/'sglang/srt/managers/pb_oeplb/modern.py'
                    source=control.read_text()
                    marker='diagnostic = False  # Full policy; byte tracing remains an independent flag.'
                    if source.count(marker)!=1:raise ValueError('Unexpected full-policy diagnostic marker')
                    source=source.replace(marker,'diagnostic = os.getenv("B300_COHORT_ONE_PAIR") == "1"')
                    compile(source,str(control),'exec');control.write_text(source)
        else:
            target=private/f'v41flash-fixed-cohort-runtime-{args.session}' if args.model=='v41flash' and args.session in ('02','05','06','07') else None
            runtime=patch_runtime(args.root,private,args.model,target_override=target)
        if args.model=='v41flash' and args.session in ('02','03','05','06','07','08'):
            patch_flash_index_trace(runtime)
        if args.pinned:
            if args.model=='v3' and args.reduction=='native':
                target=private/f'v3-fixed-cohort-pinned-runtime-{args.session}'
                if not target.exists():
                    shutil.copytree(runtime,target,ignore=shutil.ignore_patterns('__pycache__'))
                    shutil.copyfile(run.HERE/'model_fixed_cohort_hooks.py',target/'sglang/srt/managers/pb_oeplb/cohort_trace.py')
                runtime=target
            install_atomic_cohorts(runtime,args.model)
    stream=private/f'{args.model}-dual-input-01/prover_book-2048-1024-1.jsonl'
    info=check_model((args.root/'models'/args.model).resolve(),args.model)
    package=runtime/'sglang/srt'
    files=['model_executor/model_runner.py','layers/moe/topk.py','managers/data_parallel_controller.py','managers/pb_oeplb/cohort_trace.py']
    if args.model=='v41flash' and args.session in ('02','03','05','06','07','08'):
        files+=['layers/attention/dsv4/v41_indexer/selector.py','managers/pb_oeplb/flash_index_trace.py']
    if args.reduction=='native-rank':
        files+=['layers/moe/native_rank_reduce.py','layers/moe/moe_runner/deep_gemm.py','layers/moe/token_dispatcher/deepep.py']
        if args.model=='glm53':files+=['managers/pb_oeplb/moved_layer_trace.py','managers/pb_oeplb/modern.py']
    manifest=dict(model_id=args.model,model_revision=info['revision'],index_sha256=info['index_sha256'],
                  runtime_version=importlib.metadata.version('sglang'),pinned_dp=args.pinned,reduction=args.reduction,flash_deterministic=args.flash_deterministic,
                  driver_sha256=LOADED_DRIVER_SHA,workload_sha256=client.prepare(stream)[1]['workload_sha256'],
                  runtime_source_sha256={name:run.sha(package/name) for name in files},ep=8)
    if (folder/'manifest.json').exists():
        old=run.read(folder/'manifest.json')
        if any(old.get(k,False)!=manifest[k] for k in ('model_revision','index_sha256','workload_sha256','pinned_dp','reduction','flash_deterministic')):
            raise ValueError('Resume would alter fixed cohort configuration')
        if any(run.sha(package/name)!=value for name,value in old['runtime_source_sha256'].items()):
            raise ValueError('Resume would change earlier frozen runtime source')
        run.write(folder/'resume-source.json',dict(driver_sha256=LOADED_DRIVER_SHA,
                  runtime_source_sha256=manifest['runtime_source_sha256'],earlier_manifest=old['runtime_source_sha256']))
    else:run.write(folder/'manifest.json',manifest)
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        arms=('identity','repeat') if args.model=='v41flash' and args.session in ('02','06') else ARMS
        for arm in arms:
            if end-time.time()<8100 or not current_local(private,args.expected_local):
                run.event(folder,'handoff',trial=arm)
                break
            if args.model=='v41flash' and args.session=='07' and arm=='blocked':
                observed=report(folder,folder/'baseline-report')
                repeat=next((r for r in observed if r['arm']=='repeat'),None)
                if not repeat or not repeat['complete'] or repeat['outputs']!=repeat['matching_identity']:
                    run.event(folder,'deferred',trial='blocked/aero',reason='Full alternate native baseline failed exact repeat gate')
                    break
            if (folder/arm/'done.json').exists():
                continue
            if (folder/arm).exists():
                run.event(folder,'preserved_failure',trial=arm)
                continue
            try:
                signal.signal(signal.SIGALRM,alarm_timeout)
                signal.alarm(600)
                one_arm(args,folder,runtime,arm,config,stream,end)
            except Exception as exc:
                run.event(folder,'failed',trial=arm,error=type(exc).__name__)
                print(arm,type(exc).__name__,str(exc),flush=True)
                if arm=='identity':
                    break
            finally:
                signal.alarm(0)
        moved_exact=True
        if args.model=='glm53' and args.session in ('03','04'):
            moved_exact=False
            plan=folder/'aero/moved-plan-rank-0.json'
            if plan.exists() and (folder/'aero/done.json').exists() and current_local(private,args.expected_local):
                try:
                    if not (folder/'reference/done.json').exists():
                        signal.alarm(600)
                        one_arm(args,folder,runtime,'reference',config,stream,end,run.read(plan)['layer'])
                    from model_moved_layer_report import compare
                    moved=compare(folder,folder/'moved-layer-report.json')
                    moved_exact=moved['reconstructed_exact_native']
                except Exception as exc:
                    run.event(folder,'failed',trial='moved-layer-reference',error=type(exc).__name__)
                    print('moved-layer reference',type(exc).__name__,str(exc),flush=True)
                finally:signal.alarm(0)
        rows=report(folder,folder/'report')
        pristine=all(run.sha(package/name)==value for name,value in manifest['runtime_source_sha256'].items())
        passed=pristine and moved_exact and diagnostic_gate(folder,rows,config,args.model,args.reduction)
        run.write(folder/'gate.json',dict(passed=passed))
        if passed:
            formal(args,folder,private,end)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('align','run','report','prepare-formal','prepare-rank'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--model',choices=MODELS,required=True)
    parser.add_argument('--until');parser.add_argument('--port',type=int,default=31400);parser.add_argument('--out',type=Path);parser.add_argument('--arm',choices=ARMS);parser.add_argument('--session',choices=('01','02','03','04','05','06','07','08'),default='01');parser.add_argument('--pinned',action='store_true');parser.add_argument('--expected-local',default='LOCAL-063');parser.add_argument('--reduction',choices=('native','native-rank'),default='native')
    args=parser.parse_args();args.pinned=args.pinned or args.model!='v3';args.flash_deterministic=args.model=='v41flash' and args.session in ('02','03','05','07','08');os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if args.action=='align':align((args.root/'private').resolve(),args.model,args.out)
    elif args.action=='report':report(args.root/'private'/f'{args.model}-fixed-cohort-{args.session}',args.out,args.arm)
    elif args.action=='prepare-formal':prepare_formal(args.root,(args.root/'private').resolve(),args.model)
    elif args.action=='prepare-rank':reconstruction_runtime((args.root/'private').resolve(),args.model)
    else:execute(args)
