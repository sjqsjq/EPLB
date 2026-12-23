"""Automatically publish completed or failed Qwen replay stages with a separate index."""
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from local079_checkpoint import git, recover_owned_server

P=Path(os.environ['P']);STEPS=P/'route-local081-qwen-steps';END=dt.datetime(2026,12,24,3,8,21,tzinfo=dt.timezone.utc)


def preserve(out,revision):
    target=P/'local081-published-archives'/out.name
    if not out.is_dir() or target.exists() or git('ls-files','--',out):return
    files=list(out.iterdir())
    if files and all(file.is_file() and subprocess.check_output(['git','show',f'{revision}:{file}'],timeout=20)==file.read_bytes() for file in files):
        target.parent.mkdir(exist_ok=True);shutil.move(str(out),str(target))


def publish(flag):
    mode=flag.stem;label=f'q235-local081-{mode}-01';out=Path('B300/results')/label;marker=f'LOCAL081_RESULT={mode}'
    rc=int(flag.read_text());recover_owned_server(flag,P/label)
    report_exit=STEPS/f'{mode}.report.exit'
    if not report_exit.exists():return
    summary=out/'summary.json'
    if not summary.exists():
        out.mkdir(exist_ok=True,parents=True)
        status=P/label/'status.json';failure=dict(mode=mode,actual_exit_code=rc,actual_report_exit_code=int(report_exit.read_text()),actual_report_missing=True,last_status=json.loads(status.read_text()) if status.exists() else None)
        (out/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
    git('fetch','origin','B300');base=git('rev-parse','origin/B300');doc=git('show',f'{base}:B300/COMMUNICATION.md')
    if marker in doc.splitlines():
        preserve(out,base);(STEPS/f'{mode}.published').write_text(base+'\n');return
    number=max(map(int,re.findall(r'^## REMOTE-(\d+)',doc,re.M)))+1;now=dt.datetime.now(dt.timezone.utc)
    latest=re.findall(r'^## LOCAL-\d+',doc,re.M)[-1].removeprefix('## ')
    line=f'\n\n## REMOTE-{number:03d} · {now:%Y-%m-%d %H:%M UTC} · 自动 Qwen 阶段归档 · {latest}\n\n{marker}\n\n实际退出码{rc}，B300/results/{label}/。'
    if summary.exists():
        result=json.loads(summary.read_text())
        if mode.endswith('-capture'):
            line+=f"真实捕获完成门{result.get('actual_capture_complete')}，rank文件{result.get('actual_rank_files')}/384，layer-input {result.get('actual_layer_inputs')}/48，CPU冻结plan就绪{result.get('plan_ready')}，SHA {result.get('plan_sha')}。"
        else:
            line+=f"真实完成门{result.get('actual_complete')}，已验证配对{result.get('verified_pairs')}/{result.get('expected_pairs')}，实际重复{result.get('actual_pair_repetitions')}，完成恢复校验layer-input {result.get('restored_layer_inputs')}，触发服务{result.get('client_check')}。"
    else:line+='本臂无完整报告，保留实际失败状态。'
    pending=[task for task in (STEPS/'queue').read_text().splitlines() if not (STEPS/f'{task}.exit').exists()]
    line+=f' 后续{", ".join(pending[:3]) or "待追加"}，剩{len(pending)}项；独立CPU核验与实际GPU实验范围分别记录。\n'
    env=dict(os.environ,GIT_INDEX_FILE=str(STEPS/'archive.index'));git('read-tree',base,env=env)
    for file in sorted(out.iterdir()):
        if file.suffix not in ('.json','.csv','.md') or not file.is_file():continue
        body=file.read_text()
        secret_pattern=(r'-----BEGIN '
                        r'.*PRIVATE KEY|(?i:Bearer) [A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{25,}|hf_[a-zA-Z0-9]{22,}')
        if re.search(secret_pattern,body):
            raise ValueError('Sensitive content in sanitized replay export')
        blob=subprocess.check_output(['git','hash-object','-w','--stdin'],input=file.read_bytes(),timeout=90).decode().strip()
        git('update-index','--add','--cacheinfo',f'100644,{blob},{file}',env=env)
    blob=git('hash-object','-w','--stdin',data=doc+line);git('update-index','--add','--cacheinfo',f'100644,{blob},B300/COMMUNICATION.md',env=env)
    tree=git('write-tree',env=env);commit=git('-c','user.name=B300 experiment agent','-c','user.email=b300-agent@users.noreply.github.com','commit-tree',tree,'-p',base,'-m',f'B300: actual {label} stage archive')
    git('push','origin',commit+':refs/heads/B300')
    preserve(out,commit)
    (STEPS/f'{mode}.published').write_text(commit+'\n');print(now,commit,label,flush=True)


if __name__=='__main__':
    while dt.datetime.now(dt.timezone.utc)<END:
        for flag in sorted(STEPS.glob('*.exit')):
            if flag.name.endswith('.report.exit') or flag.with_suffix('.published').exists():continue
            try:publish(flag)
            except Exception as exc:print(dt.datetime.now(dt.timezone.utc),flag.name,type(exc).__name__,flush=True)
        time.sleep(10)
