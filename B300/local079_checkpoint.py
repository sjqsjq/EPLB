"""Publish finished LOCAL-079 arms from an independent Git index while GPU queue continues."""
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

P=Path(os.environ['P']);STEPS=P/'route-local079-v3-steps';END=dt.datetime(2026,12,24,3,8,21,tzinfo=dt.timezone.utc)

def git(*args,env=None,data=None):
    return subprocess.check_output(['git',*map(str,args)],env=env,input=data,text=True,timeout=90).strip()

def preserve_local_archive(out,revision):
    if not out.is_dir() or git('ls-files','--',out):return
    files=list(out.iterdir());target=P/'local079-published-archives'/out.name
    if target.exists():return
    for f in files:
        if not f.is_file() or subprocess.check_output(['git','show',f'{revision}:{f}'],timeout=20)!=f.read_bytes():return
    target.parent.mkdir(exist_ok=True);shutil.move(str(out),str(target))


def recover_owned_server(flag,folder):
    if int(flag.read_text())==0:return
    path=folder/'pid.json'
    if not path.exists():return
    info=json.loads(path.read_text());pid=info['pid'];proc=Path(f'/proc/{pid}')
    if not proc.exists():return
    try:
        stat=(proc/'stat').read_text().rsplit(')',1)[1].split();start_ticks=int(stat[19]);boot=int(next(x.split()[1] for x in Path('/proc/stat').read_text().splitlines() if x.startswith('btime ')))
        start=boot+start_ticks/os.sysconf('SC_CLK_TCK')
        if abs(start-info['started_ns']/1e9)>5 or os.getpgid(pid)!=pid:return
        actual=(proc/'cmdline').read_bytes().split(b'\0');expected=[x.encode() for x in json.loads((folder/'launch.json').read_text())['argv']]
        if actual[1:len(expected)]!=expected[1:]:return
        os.killpg(pid,signal.SIGTERM)
    except (FileNotFoundError,ProcessLookupError):return


def publish(flag):
    flow,arm=flag.stem.rsplit('-',1);label=f'v3-local079-{flow}-{arm}-01';out=Path('B300/results')/label;marker=f'LOCAL079_RESULT={flow}-{arm}'
    rc=int(flag.read_text());recover_owned_server(flag,P/label);summary=out/'summary.json'
    if not summary.exists() and time.time()-flag.stat().st_mtime<45:return
    if not summary.exists():
        out.mkdir(exist_ok=True,parents=True);status=P/label/'status.json';failure=dict(flow=flow,arm=arm,actual_exit_code=rc,actual_report_missing=True,last_status=json.loads(status.read_text()) if status.exists() else None)
        (out/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
    result=json.loads(summary.read_text()) if summary.exists() else failure
    git('fetch','origin','B300');sha=git('rev-parse','origin/B300');doc=git('show',f'{sha}:B300/COMMUNICATION.md');(P/'remote-COMMUNICATION.md').write_text(doc+'\n')
    if marker in doc.splitlines():
        preserve_local_archive(out,sha);(STEPS/f'{flow}-{arm}.published').write_text(sha+'\n');return
    queue_path=STEPS/'queue.pending-handoff' if (STEPS/'queue.pending-handoff').exists() else STEPS/'queue'
    queue_lines=queue_path.read_text().splitlines()
    if flow=='prover' and arm in ('eplbcontig','eplbcontig2','eplballtoall') and result.get('actual_complete') and result.get('actual_backend_verified') and result.get('actual_same_target_pool'):
        for next_flow in ('book','dual','decode','c256'):
            row=f'{next_flow} {arm}';preceding=f'{next_flow} static'
            if row not in queue_lines:queue_lines.insert(queue_lines.index(preceding)+1,row)
        tmp=queue_path.with_suffix('.rewrite');tmp.write_text('\n'.join(queue_lines)+'\n');tmp.replace(queue_path)
    pending=[]
    for row in queue_lines:
        if len(row.split())!=2:continue
        f,a=row.split()
        if not (STEPS/f'{f}-{a}.exit').exists():pending.append(f'{f}/{a}')
    number=max(map(int,re.findall(r'^## REMOTE-(\d+)',doc,re.M)))+1;now=dt.datetime.now(dt.timezone.utc)
    latest=re.findall(r'^## LOCAL-\d+',doc,re.M)[-1].removeprefix('## ')
    active='队列准备'
    if pending:
        current=pending[0].replace('/','-');folder=P/f'v3-local079-{current}-01';pid=folder/'pid.json';state=folder/'status.json'
        active=f'{pending[0]}，PID {json.loads(pid.read_text())["pid"] if pid.exists() else "尚未记录"}，阶段 {json.loads(state.read_text()).get("action") if state.exists() else "待实际启动"}'
    line=f'\n\n## REMOTE-{number:03d} · {now:%Y-%m-%d %H:%M UTC} · 自动逐臂归档 · {latest} {flow}/{arm}\n\n{marker}\n\n实际退出码{rc}，结果 {label}。'
    if summary.exists():line+=f"请求完成{result.get('completed')}，全流req/s {result.get('requests_per_s')}，真实后端门{result.get('actual_backend_verified')}，同目标池{result.get('actual_same_target_pool')}，各rank池{result.get('actual_pool_values')}，mean/P90 TTFT {result.get('mean_ttft_ms')}/{result.get('p90_ttft_ms')} ms，输出匹配{result.get('output_matches_native')}，真实提交{result.get('commits')}、动态完成{result.get('actual_timed_eplb_events')}。"
    else:line+='本臂未生成完整汇总，实际失败状态保存，待CPU诊断。'
    line+=f' B300/results/{label}/。当前 {active}，剩{len(pending)}项；后续队列 {", ".join(pending[:3]) or "待追加"}，单臂结束不停止整队。\n'
    env=dict(os.environ,GIT_INDEX_FILE=str(STEPS/'archive.index'));git('read-tree',sha,env=env)
    for file in sorted(out.iterdir()):
        if file.suffix not in ('.json','.csv','.md') or not file.is_file():continue
        body=file.read_text()
        secret_pattern=(r'-----BEGIN '
                        r'.*PRIVATE KEY|(?i:Bearer) [A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{25,}|hf_[a-zA-Z0-9]{22,}')
        if re.search(secret_pattern,body):raise ValueError('Sensitive content found in sanitized result')
        blob=git('hash-object','-w','--stdin',data=body);git('update-index','--add','--cacheinfo',f'100644,{blob},{file}',env=env)
    queue_blob=git('hash-object','-w','--stdin',data='\n'.join(queue_lines)+'\n');git('update-index','--add','--cacheinfo',f'100644,{queue_blob},B300/local079_v3_queue.txt',env=env)
    blob=git('hash-object','-w','--stdin',data=doc+line);git('update-index','--add','--cacheinfo',f'100644,{blob},B300/COMMUNICATION.md',env=env)
    tree=git('write-tree',env=env);commit=git('-c','user.name=B300 experiment agent','-c','user.email=b300-agent@users.noreply.github.com','commit-tree',tree,'-p',sha,'-m',f'B300: archive actual {label}')
    git('push','origin',commit+':refs/heads/B300');preserve_local_archive(out,commit);(STEPS/f'{flow}-{arm}.published').write_text(commit+'\n');print(now,commit,label,flush=True)

if __name__=='__main__':
    while dt.datetime.now(dt.timezone.utc)<END:
        for flag in sorted(STEPS.glob('*.exit')):
            if flag.with_suffix('.published').exists():continue
            try:publish(flag)
            except Exception as exc:print(dt.datetime.now(dt.timezone.utc),flag.name,type(exc).__name__,flush=True)
        time.sleep(10)
