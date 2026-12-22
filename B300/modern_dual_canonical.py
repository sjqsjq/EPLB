"""Independent modern SGLang two-domain canonical combine correctness diagnostic."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if __package__:
    from . import modern,modern_pilot,models,run,client,engine,qwen_extended,qwen_extended_variant
    from .v3_dual_canonical import probes, measured_agreement, measurement_fields, verify_reduction_logs, native_agreement, request_p90
else:
    import modern,modern_pilot,models,run,client,engine,qwen_extended,qwen_extended_variant
    from v3_dual_canonical import probes, measured_agreement, measurement_fields, verify_reduction_logs, native_agreement, request_p90

MODES=('native','audit','timed')
COUNT=2048


def prepare(private,mid,model):
    folder=private/f'{mid}-dual-input-01';folder.mkdir(exist_ok=True)
    path=folder/'prover_book-2048-1024-1.jsonl';checksum=path.with_suffix('.sha256')
    if not path.exists():
        with path.with_suffix('.metadata.json').open('x') as f:
            subprocess.run([sys.executable,str(run.HERE/'workload.py'),'--model',str(model),
                '--scenario','prover_book','--count',str(COUNT),'--input-len','1024','--output-len','1',
                '--out',str(path)],stdout=f,check=True,timeout=900)
        checksum.write_text(run.sha(path))
    if checksum.read_text().strip()!=run.sha(path):raise ValueError('Modern dual stream checksum changed')
    _,meta=client.prepare(path)
    if (meta['scenario'],meta['count'],meta['input_len'],meta['output_len'])!=('prover_book',COUNT,1024,1):
        raise ValueError('Unexpected modern dual workload')
    return path,meta


def gate(folder):
    reference=probes(folder/'identity')
    if reference is None:raise ValueError('Missing Identity probes')
    for method in ('identity','repeat','aero'):
        path=folder/method
        if not (path/'done.json').is_file() or probes(path)!=reference:
            raise ValueError('Canonical serial or arm agreement failed')
        summary=run.read(path/'summary.json')
        if method!='identity' and summary['reference_match_rate']!=1:
            raise ValueError('Canonical concurrent output agreement failed')
    audit=run.read(folder/'aero'/'audit.json')
    if audit['commits']<=0 or audit['staging_skips'] or audit['issued_pairs']!=audit['committed_pairs']:
        raise ValueError('Missing complete actual online migration')


def launch(args):
    if importlib.metadata.version('sglang')!='1.0.1':raise ValueError('Use pinned modern environment')
    private=(args.root/'private').resolve();mid=args.model_id;mode=args.mode
    old=private/'q235-prover-book-01'
    end=qwen_extended.check_extension(args,run.read(private/'q235-prefill-01/manifest.json'),run.read(old/'manifest.json'))
    model=(args.root/'models'/mid).resolve();index=models.check_model(model,mid)
    stream,info=prepare(private,mid,model)
    if args.prepare_only:
        print(mid,'new frozen dual stream',info['workload_sha256']);return
    reduction='virtual' if args.virtual_rank else 'canonical'
    folder=private/f'{mid}-dual-{reduction}-{mode}-01';canonical=mode!='native'
    source=(args.overlay if canonical else args.root/'runtime/modern-aero').resolve()
    package=source/'sglang/srt'
    files=list((package/'managers/pb_oeplb').glob('*.py'))+[package/name for name in (
        'model_executor/model_runner.py','layers/moe/topk.py','layers/moe/token_dispatcher/deepep.py',
        'layers/moe/moe_runner/deep_gemm.py')]
    if canonical:files.append(package/'layers/moe/canonical_moe_reduce.py')
    if args.virtual_rank:
        files.extend(package/'layers/moe'/name for name in ('virtual_rank_reduce.py','fused_moe_triton/layer.py'))
    hashes={str(f.relative_to(package)):run.sha(f) for f in files}
    if mode=='timed':
        previous=private/f'{mid}-dual-{reduction}-audit-01';gate(previous)
        native=private/f'{mid}-dual-canonical-native-01'
        if not native_agreement(previous/'identity',native/'identity'):
            raise ValueError('Canonical/native serial or full-stream disagreement; withhold timing')
    command=modern_pilot.command(mid,model,args.port)
    config=dict(mode=mode,canonical=canonical,virtual_rank=args.virtual_rank,index=index,source_sha256=hashes,argv=command,
                workload_sha256=info['workload_sha256'],end=end,client_sha256=run.sha(run.HERE/'client.py'))
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if folder.is_symlink() or folder.resolve().parent!=private:raise ValueError('Invalid private diagnostic directory')
        folder.mkdir(exist_ok=True)
        manifest=folder/'manifest.json'
        if manifest.exists() and run.read(manifest)!=config:raise ValueError('Changed diagnostic manifest')
        if not manifest.exists():run.write(manifest,config)
        failures=[]
        for arm in (('identity',) if not canonical else ('identity','repeat','aero')):
            dest=folder/arm
            if (dest/'done.json').exists():continue
            if dest.exists():raise FileExistsError('Preserve incomplete diagnostic arm')
            if end-time.time()<8100 or (folder/'STOP').exists():raise InterruptedError('Preserve closeout reserve or operator stop')
            env=modern_pilot.flags(arm,mid)
            env.update(AERO_CANONICAL_MOE_SUM=str(int(canonical)),
                       AERO_VIRTUAL_RANK_SUM=str(int(args.virtual_rank)),
                       AERO_VERIFY_MIGRATION_BYTES=str(int(mode=='audit' and arm=='aero')))
            dest.mkdir();run.write(dest/'launch.json',dict(argv=command,env=env,code_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=run.ROOT,text=True).strip()))
            run.event(folder,'starting',trial=arm,mode=mode)
            url=f'http://127.0.0.1:{args.port}'
            with (dest/'server.log').open('wb') as fp:
                proc=subprocess.Popen(command,env=dict(os.environ,PYTHONPATH=str(source),**env),
                                       start_new_session=True,stdout=fp,stderr=subprocess.STDOUT)
                try:
                    modern.ready(proc,url,model,min(end-2700,time.time()+2100),dest/'server.log')
                    run.event(folder,'measuring',trial=arm,mode=mode)
                    cmd=[sys.executable,str(run.HERE/'client.py'),'--requests',str(stream),'--url',url,
                         '--concurrency','128','--probes','4','--out',str(dest)]
                    if arm!='identity':cmd.extend(['--reference',str(folder/'identity')])
                    with (dest/'client.log').open('w') as log:
                        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,
                                       timeout=min(1800,max(1,end-2700-time.time())))
                    if proc.poll() is not None:raise ValueError('Server exited')
                    modern_pilot.validate(folder,arm)
                    if canonical:
                        spec=models.MODELS[mid]
                        verify_reduction_logs(dest,range(spec.dense_layers,spec.layers),args.virtual_rank)
                        if mode=='audit' and arm=='aero':
                            qwen_extended_variant.audit_bytes(dest,run.read(dest/'audit.json')['commits'])
                    run.write(dest/'done.json',dict(arm=arm,scope=mode))
                    run.event(folder,'done',trial=arm,mode=mode)
                except Exception as exc:
                    failures.append(arm);run.event(folder,'failed',trial=arm,error=type(exc).__name__,mode=mode)
                finally:run.stop(proc)
            if arm in failures and (dest/'server.log').exists():
                run.write(dest/'failure-audit.json',engine.audit(dest/'server.log','aero' if arm=='aero' else 'identity'))
            if arm=='identity' and arm in failures:break
        if failures:raise RuntimeError('Modern diagnostic failed arms: '+str(failures))
        if canonical:gate(folder)
        if mode=='timed' and not native_agreement(folder/'identity',native/'identity'):
            raise ValueError('Timed canonical/native output mismatch; retain diagnostic observations')


def report(folder,out,native):
    cfg=run.read(folder/'manifest.json');mode=cfg['mode'];reference=probes(native/'identity') if native else None
    internal=probes(folder/'identity');paired=False
    if mode!='native':
        try:
            gate(folder)
            spec=models.MODELS[folder.name.split('-dual-',1)[0]]
            for arm in ('identity','repeat','aero'):
                verify_reduction_logs(folder/arm,range(spec.dense_layers,spec.layers),cfg.get('virtual_rank',False))
            if mode == 'audit':
                qwen_extended_variant.audit_bytes(folder/'aero',run.read(folder/'aero/audit.json')['commits'])
            paired=True
        except (FileNotFoundError,ValueError,TypeError):pass
    native_exact = native is not None and native_agreement(folder/'identity',native/'identity')
    rows=[]
    for arm in ('identity','repeat','aero'):
        path=folder/arm
        if not path.exists():continue
        summary=run.read(path/'summary.json') if (path/'summary.json').exists() else {}
        audit=run.read(path/'audit.json') if (path/'audit.json').exists() else run.read(path/'failure-audit.json') if (path/'failure-audit.json').exists() else {}
        serial=probes(path)
        rows.append(dict(mode=mode,method=arm,valid=(path/'done.json').exists(),paired_valid=paired,
            completed=summary.get('completed'),errors=summary.get('errors'),probes_match=summary.get('probes_match'),
            same_stack_reference_match=measured_agreement(path,folder/'identity'),native_serial_matches=sum(a==b for a,b in zip(serial[0],reference[0])) if serial and reference else '',
            native_reference_match=measured_agreement(path,native/'identity' if native else None),
            serial_native_exact=serial is not None and serial == reference,
            own_serial_matches=sum(a==b for a,b in zip(serial[0],internal[0])) if serial and internal else '',
            commits=audit.get('commits'),committed_pairs=audit.get('committed_pairs'),migration_outcome=audit.get('migration_outcome'),
            **measurement_fields(summary,mode,(path/'done.json').exists(),paired,native_exact,request_p90(path))))
    if not rows:raise ValueError('No diagnostic arms')
    from csv import DictWriter
    out.mkdir(parents=True,exist_ok=False)
    with (out/'summary.csv').open('x',newline='') as fp:
        w=DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    reduction=('Native original DeepEP reduction, with AERO and optional canonical/virtual paths disabled.' if mode=='native' else
               'Original logical rank grouping applies FP32 fused weighted accumulation, BF16 rounding per virtual rank, and rank-ordered final sum.'
               if cfg.get('virtual_rank') else 'Canonical mode transports per-slot unweighted expert results and accumulates source-ordered FP32 with one BF16 final rounding.')
    validation=('Native reference complete-stream and serial probe validation.' if mode=='native' else 'The modified numerical path is tested against its own Identity and earlier native same-input serial probes and all concurrent outputs; actual byte and map audits required in diagnostic arm.')
    (out/'provenance.md').write_text(f'''# Modern {folder.name} {mode}

Pinned separate SGLang 1.0.1 EP8 runtime, new dual-domain 2048×1024/1 C128 stream `{cfg['workload_sha256']}`. Model revision `{cfg['index']['revision']}`, index SHA256 `{cfg['index']['index_sha256']}`, client SHA256 `{cfg['client_sha256']}`. Source hashes `{cfg['source_sha256']}`. {reduction} {validation} Complete measured rates and TTFT are retained with their measurement scope; only `online_timed` rows can carry validated paired performance. Agreement fields are exact output fractions on complete ordered streams, and serial agreement checks both probe stages. Raw requests, operands and logs stay private.
''')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--until',required=True);p.add_argument('--confirmed',action='store_true',required=True)
    p.add_argument('--model-id',choices=modern.NEW,required=True);p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--overlay',type=Path);p.add_argument('--port',type=int,default=31083)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--report-out',type=Path)
    p.add_argument('--virtual-rank',action='store_true')
    args=p.parse_args();args.root=args.root.resolve();os.umask(0o077)
    if args.virtual_rank and args.mode=='native':p.error('Reuse the native canonical reference for the virtual rank mode')
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if args.report_out:
        private=args.root/'private';native=private/f'{args.model_id}-dual-canonical-native-01'
        reduction='virtual' if args.virtual_rank else 'canonical'
        report(private/f'{args.model_id}-dual-{reduction}-{args.mode}-01',args.report_out,native if native.exists() else None)
    else:launch(args)
