"""Independent V3 two-domain correctness diagnostic for source-ordered expert summation."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

if __package__:
    from . import run,export,engine,client,qwen_extended,qwen_extended_variant
else:
    import run,export,engine,client,qwen_extended,qwen_extended_variant

MODES=('native','audit','timed')
COUNT=2048


def prepare(private,model):
    folder=private/'v3-dual-input-01';folder.mkdir(exist_ok=True)
    job=run.Trial('pilot',8,COUNT,1024,1,128,1,'prover_book','identity','v3')
    path=folder/job.stream
    checksum=path.with_suffix('.sha256')
    if not path.exists():
        with path.with_suffix('.metadata.json').open('x') as f:
            subprocess.run([sys.executable,str(run.HERE/'workload.py'),'--model',str(model),
                '--scenario','prover_book','--count',str(COUNT),'--input-len','1024','--output-len','1',
                '--out',str(path)],stdout=f,check=True,timeout=900)
        checksum.write_text(run.sha(path))
    if checksum.read_text().strip()!=run.sha(path):raise ValueError('V3 dual stream checksum changed')
    _,meta=client.prepare(path)
    if (meta['scenario'],meta['count'],meta['input_len'],meta['output_len'])!=('prover_book',COUNT,1024,1):
        raise ValueError('Wrong V3 dual-stream input')
    return path,meta


def probes(folder):
    rows=[]
    for stage in ('probes_before','probes_after'):
        path=folder/(stage+'.jsonl')
        if not path.is_file(): return None
        rows.append([(r['index'],r['input_sha256'],r['output_sha256']) for l in path.open()
                     if 'error' not in (r:=json.loads(l))])
    return rows if all(len(r)==4 for r in rows) else None


def measured_agreement(folder, reference):
    if reference is None:
        return None
    def read(path):
        file = path / 'requests.jsonl'
        if not file.is_file():
            return []
        with file.open() as stream:
            return [r for line in stream if 'error' not in (r := json.loads(line))]
    rows, expected = read(folder), read(reference)
    if len(rows) != COUNT or len(expected) != COUNT:
        return None
    return client.agreement(rows, expected)


def native_agreement(folder, reference):
    expected=probes(reference)
    return expected is not None and probes(folder)==expected and measured_agreement(folder,reference)==1


def request_p90(folder):
    file=folder/'requests.jsonl'
    if not file.is_file():return None
    with file.open() as stream:rows=[json.loads(line) for line in stream]
    if len(rows)!=COUNT or any('error' in r or r['ttft_ms'] is None for r in rows):return None
    values=sorted(r['ttft_ms'] for r in rows)
    return values[math.ceil(.9*COUNT)-1]


def measurement_fields(summary, mode, valid, paired, native_exact, p90=None):
    complete = summary.get('completed') == COUNT and summary.get('errors') == 0
    formal = mode == 'timed' and valid and paired and native_exact
    scope = 'diagnostic'
    if mode == 'native' and valid:
        scope = 'native'
    elif formal:
        scope = 'online_timed'
    return dict(measurement_scope=scope, observed_requests_per_s=summary.get('requests_per_s') if complete else '',
                observed_mean_ttft_ms=summary.get('mean_ttft_ms') if complete else '',
                observed_p90_ttft_ms=p90 if complete else '',
                observed_p95_ttft_ms=summary.get('p95_ttft_ms') if complete else '',
                requests_per_s=summary.get('requests_per_s') if formal else '',
                mean_ttft_ms=summary.get('mean_ttft_ms') if formal else '',p90_ttft_ms=p90 if formal else '')


def verify_reduction_logs(path, layers, virtual=False, native_rank=False):
    canonical={r:0 for r in range(8)}
    grouped={r:set() for r in range(8)}
    reconstructed={r:set() for r in range(8)}
    with (path/'server.log').open(errors='replace') as stream:
        for line in stream:
            if not (rank:=engine._RANK.search(line)):
                continue
            r=int(rank[1])
            canonical[r]+=int('[AERO-CANONICAL]' in line)
            if m:=re.search(r'\[AERO-VIRTUAL-RANK\] layer=(\d+)',line):
                grouped[r].add(int(m[1]))
            if m:=re.search(r"\[AERO-NATIVE-RANK\] layer=(\d+)",line):
                reconstructed[r].add(int(m[1]))
    if any(n<len(layers) for n in canonical.values()):
        raise ValueError('Canonical path coverage missing on a rank')
    if virtual and any(seen!=set(layers) for seen in grouped.values()):
        raise ValueError('Virtual rank path layer coverage differs')
    if native_rank and any(seen!=set(layers) for seen in reconstructed.values()):
        raise ValueError('Native original-rank reconstruction layer coverage differs')


def verify_audit(folder):
    records=[]
    for method in ('identity','repeat','aero'):
        path=folder/'runs'/f'pilot-prover_book-01-{method}'
        item=export.read_run(path/'done.json');records.append(item)
    if any(export.compare(item,records[0])['probe_mismatches'] for item in records[1:]):
        raise ValueError('Canonical serial agreement failed')
    if any(export.compare(item,records[0])['matching_requests']!=COUNT for item in records[1:]):
        raise ValueError('Canonical concurrent output agreement failed')
    aero=records[-1][0]
    if (aero['commits']<=0 or aero['staging_skips'] or aero['issued_pairs']!=aero['committed_pairs']
            or aero['issued_plans']!=aero['commits']):
        raise ValueError('Canonical AERO did not complete all actual migrations')


def launch(args):
    private=(args.root/'private').resolve()
    old=private/'q235-prover-book-01'
    end=qwen_extended.check_extension(args,run.read(private/'q235-prefill-01/manifest.json'),run.read(old/'manifest.json'))
    args.model=(args.root/'models/v3').resolve();args.model_id='v3';args.baselines='identity'
    args.preflight=args.preflight or private/'v3.strict.json'
    os.environ['B300_STATIC_PROFILE']=str(run.HERE/'profiles/logical_count_235b.json')
    canonical=args.mode!='native'
    flags=dict(AERO_CANONICAL_MOE_SUM='1' if canonical else '0',
               AERO_VIRTUAL_RANK_SUM=str(int(args.virtual_rank)),
               AERO_NATIVE_RANK_REDUCE=str(int(args.native_rank_reduce)),
               AERO_VERIFY_NATIVE_RANK=str(int(args.native_rank_reduce and args.mode=='audit')),
               AERO_VERIFY_MIGRATION_BYTES='1' if args.mode=='audit' else '0',B300_STAGING_MIB='6144')
    os.environ.update(flags)
    path,info=prepare(private,args.model)
    if args.prepare_only:
        print('V3 dual stream verified',info['workload_sha256']);return
    reduction = 'native-rank' if args.native_rank_reduce else 'virtual' if args.virtual_rank else 'canonical'
    folder=private/f'v3-dual-{reduction}-{args.mode}-01'
    if folder.is_symlink() or folder.resolve().parent!=private:raise ValueError('Invalid diagnostic output directory')
    if args.mode=='timed':
        verify_audit(private/f'v3-dual-{reduction}-audit-01')
        native=private/'v3-dual-canonical-native-01/runs/pilot-prover_book-01-identity'
        prior=private/f'v3-dual-{reduction}-audit-01/runs/pilot-prover_book-01-identity'
        if not native_agreement(prior,native):raise ValueError('Canonical/native serial or full-stream mismatch; timed experiment withheld')
    with (private/'.campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder.mkdir(exist_ok=True);(folder/'inputs').mkdir(exist_ok=True)
        stream=folder/'inputs'/path.name
        if not stream.exists():
            # Copy files, rather than modifying the shared frozen stream.
            import shutil
            for ext in ('.jsonl','.sha256','.metadata.json'):
                shutil.copyfile(path.with_suffix(ext),stream.with_suffix(ext))
        if run.sha(stream)!=run.sha(path):raise ValueError('Changed diagnostic stream')
        import sglang
        package=Path(sglang.__file__).resolve().parent/'srt/layers/moe'
        source={str(f.relative_to(package)):run.sha(f) for f in (
                package/'moe_runner/deep_gemm.py',package/'token_dispatcher/deepep.py')}
        if canonical:
            helper=package/'canonical_moe_reduce.py';source[helper.name]=run.sha(helper)
            if 'AERO_CANONICAL_MOE_SUM' not in (package/'moe_runner/deep_gemm.py').read_text():
                raise ValueError('Canonical path missing from isolated runtime')
        if args.virtual_rank:
            for f in (package/'virtual_rank_reduce.py',package/'fused_moe_triton/layer.py'):
                source[str(f.relative_to(package))]=run.sha(f)
            if 'AERO-VIRTUAL-RANK' not in (package/'token_dispatcher/deepep.py').read_text():
                raise ValueError('Virtual rank path missing from isolated runtime')
        if args.native_rank_reduce:
            source['native_rank_reduce.py']=run.sha(package/'native_rank_reduce.py')
            if 'AERO-NATIVE-RANK' not in (package/'token_dispatcher/deepep.py').read_text():
                raise ValueError('Native-rank reconstruction path missing from runtime')
        config=dict(mode=args.mode,flags=flags,source_sha256=source,workload_sha256=info['workload_sha256'],end=end)
        config_path=folder/'diagnostic.json'
        if config_path.exists() and run.read(config_path)!=config:raise ValueError('Changed diagnostic configuration')
        if not config_path.exists():run.write(config_path,config)
        manifest=run.session(args,folder)
        failures=[]
        for method in (('identity',) if not canonical else ('identity','repeat','aero')):
            job=run.Trial('pilot',8,COUNT,1024,1,128,1,'prover_book',method,'v3')
            arm=folder/'runs'/job.key;done=arm/'done.json'
            if not done.is_file():
                if arm.exists():raise FileExistsError('Preserve earlier partial arm')
                if end-time.time()<8100:raise InterruptedError('Preserve allocation reserve')
                run.event(folder,'starting',trial=job.key,mode=args.mode)
                try:
                    run.run_one(args,folder,job,manifest)
                except Exception as exc:
                    failures.append(method)
                    if (arm/'server.log').is_file():run.write(arm/'failure-audit.json',engine.audit(arm/'server.log','aero' if method=='aero' else 'identity'))
                    run.event(folder,'failed',trial=job.key,error=type(exc).__name__)
                    if method=='identity':break
                    continue
            item=export.read_run(done);row=item[0]
            if row['workload_sha256']!=info['workload_sha256']:raise ValueError('Diagnostic input mismatch')
            if canonical:
                verify_reduction_logs(arm,range(3,61),args.virtual_rank,args.native_rank_reduce)
                if args.mode=='audit' and method=='aero':
                    qwen_extended_variant.audit_bytes(arm,row['commits'])
            run.event(folder,'checked',trial=job.key,commits=row['commits'],requests=row['requests'],mode=args.mode)
        if failures:raise RuntimeError('Retain failed diagnostic arms: '+str(failures))
        if canonical:verify_audit(folder)
        if args.mode=='timed' and not native_agreement(folder/'runs/pilot-prover_book-01-identity',native):
            raise ValueError('Timed canonical/native output mismatch; retain diagnostic observations')


def report(folder,out,native):
    config=run.read(folder/'diagnostic.json');mode=config['mode'];out.mkdir(parents=True,exist_ok=False)
    paired_valid=False
    if mode!='native':
        try:
            verify_audit(folder)
            for method in ('identity','repeat','aero'):
                verify_reduction_logs(folder/'runs'/f'pilot-prover_book-01-{method}',range(3,61),
                                      config['flags'].get('AERO_VIRTUAL_RANK_SUM')=='1',
                                      config['flags'].get('AERO_NATIVE_RANK_REDUCE')=='1')
            if mode == 'audit':
                aero_path = folder / 'runs/pilot-prover_book-01-aero'
                qwen_extended_variant.audit_bytes(aero_path, export.read_run(aero_path/'done.json')[0]['commits'])
            paired_valid=True
        except (ValueError,FileNotFoundError,TypeError):
            pass
    native_path = native/'runs/pilot-prover_book-01-identity' if native else None
    identity_path = folder/'runs/pilot-prover_book-01-identity'
    rows=[];reference=probes(native_path) if native_path else None
    identity=probes(identity_path)
    native_exact = native_path is not None and native_agreement(identity_path,native_path)
    for path in sorted((folder/'runs').glob('pilot-prover_book-01-*')):
        if not path.is_dir():continue
        done=path/'done.json';summary=run.read(path/'summary.json') if (path/'summary.json').exists() else {}
        audit=run.read(path/'audit.json') if (path/'audit.json').exists() else run.read(path/'failure-audit.json') if (path/'failure-audit.json').exists() else {}
        serial=probes(path);marker=virtual_marker=native_rank_marker=0
        if (path/'server.log').exists():
            with (path/'server.log').open(errors='replace') as f:
                for line in f:
                    marker+=int('[AERO-CANONICAL]' in line);virtual_marker+=int('[AERO-VIRTUAL-RANK]' in line)
                    native_rank_marker+=int('[AERO-NATIVE-RANK]' in line)
        rows.append(dict(mode=mode,method=path.name.rsplit('-',1)[-1],valid=done.is_file(),paired_valid=paired_valid,completed=summary.get('completed'),
            errors=summary.get('errors'),probes_match=summary.get('probes_match'),
            serial_before_native_matches=sum(a==b for a,b in zip(serial[0],reference[0])) if serial and reference else '',
            serial_before_identity_matches=sum(a==b for a,b in zip(serial[0],identity[0])) if serial and identity else '',
            serial_native_exact=serial is not None and serial == reference,
            same_stack_reference_match=measured_agreement(path,identity_path),
            native_reference_match=measured_agreement(path,native_path),
            commits=audit.get('commits'),committed_pairs=audit.get('committed_pairs'),migration_outcome=audit.get('migration_outcome'),
            canonical_path_log_count=marker,virtual_rank_path_log_count=virtual_marker,native_rank_path_log_count=native_rank_marker,
            **measurement_fields(summary,mode,done.is_file(),paired_valid,native_exact,request_p90(path))))
    if not rows:raise ValueError('No diagnostic arms to report')
    with (out/'summary.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    reduction = ('Native original DeepEP reduction, with AERO and optional canonical/virtual paths disabled.' if mode=='native' else
                 'Original logical rank reconstruction uses the native Triton gather kernel per original logical rank, BF16 partials, and ascending-rank FP32 addition matching the local DeepEP intranode combine source. Audit also compares against the same-input real native gather/combine while the placement remains trivial.' if config['flags'].get('AERO_NATIVE_RANK_REDUCE')=='1' else
                 'Original logical rank grouping applies FP32 fused weighted accumulation, BF16 rounding per virtual rank, and rank-ordered final sum.'
                 if config['flags'].get('AERO_VIRTUAL_RANK_SUM')=='1' else
                 'Canonical mode transports one unweighted top-k slot at a time and sums at the source in original slot order, retaining one BF16 cast after accumulation.')
    (out/'provenance.md').write_text(f'''# V3 dual-domain {mode} diagnostic

Frozen {COUNT}×1024/1, 1024 Prover completely drained then 1024 BookCorpus, one server and continuous clock. This is a new dual-domain diagnostic. Flags `{config['flags']}`, pinned source hashes `{config['source_sha256']}`. {reduction} The modified numerical backend requires full native and within-backend serial and concurrent-output checks. Complete measured request rates and TTFT are retained with their measurement scope; only `online_timed` rows can carry validated paired performance. Agreement fields are exact output fractions on complete ordered streams, and serial agreement checks both probe stages. Raw logs and operands stay private.
''')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--until',required=True)
    p.add_argument('--confirmed',action='store_true',required=True);p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--preflight',type=Path);p.add_argument('--port',type=int,default=31080);p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--virtual-rank',action='store_true')
    p.add_argument('--native-rank-reduce',action='store_true')
    p.add_argument('--report-out',type=Path)
    args=p.parse_args();args.root=args.root.resolve();os.umask(0o077)
    if args.native_rank_reduce and not args.virtual_rank:
        p.error('--native-rank-reduce requires --virtual-rank')
    if args.virtual_rank and args.mode=='native':
        p.error('Reuse the native canonical reference for the virtual rank mode')
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if args.report_out:
        private=args.root/'private';native=private/'v3-dual-canonical-native-01'
        reduction='native-rank' if args.native_rank_reduce else 'virtual' if args.virtual_rank else 'canonical'
        report(private/f'v3-dual-{reduction}-{args.mode}-01',args.report_out,native if native.exists() else None)
    else:launch(args)
