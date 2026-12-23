"""Replace the original queue supervisor only at the idle boundary before Decode."""
import json
import os
from pathlib import Path
import subprocess
import time
import datetime as dt

P=Path(os.environ['P']);STEPS=P/'route-local079-v3-steps';QUEUE=STEPS/'queue';PENDING=STEPS/'queue.pending-handoff';SESSION='aero-route-local079-v3';REPO=Path.cwd()
END=dt.datetime(2026,12,24,0,53,21,tzinfo=dt.timezone.utc)

def atomic(path,body):
    tmp=path.with_name(path.name+'.handoff.tmp');tmp.write_text(body);tmp.replace(path)

def main():
    while dt.datetime.now(dt.timezone.utc)<END:
        if (STEPS/'decode-handoff.done').exists():return
        if not PENDING.exists():
            lines=QUEUE.read_text().splitlines();pending=[line for line in lines if len(line.split())==2 and not (STEPS/('-'.join(line.split())+'.exit')).exists()]
            if len(pending)<2 or pending[1].split()[0]!='decode':time.sleep(10);continue
            # A running predecessor remains the sole GPU owner. Save every future
            # arm before temporarily limiting the old loop's list to that arm.
            current=pending[0];log=(STEPS/'progress.log').read_text().splitlines()
            if not any(f'starting {current}' in line for line in log[-5:]):time.sleep(5);continue
            atomic(PENDING,'\n'.join(lines)+'\n');atomic(QUEUE,'\n'.join(lines[:lines.index(current)+1])+'\n')
            print('pending list preserved; waiting for actual idle boundary after',current,flush=True)
        else:
            lines=PENDING.read_text().splitlines();current=QUEUE.read_text().splitlines()[-1]
        marker=STEPS/('-'.join(current.split())+'.exit')
        log=(STEPS/'progress.log').read_text().splitlines()
        if not marker.exists() or not log or 'waiting for appended queue tasks' not in log[-1]:time.sleep(2);continue
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if apps:time.sleep(5);continue
        subprocess.run(['tmux','kill-session','-t','='+SESSION],check=True)
        atomic(QUEUE,PENDING.read_text());PENDING.unlink()
        subprocess.run(['tmux','new-session','-d','-s',SESSION,f'cd {REPO} && bash B300/local079_v3_queue.sh'],check=True)
        (STEPS/'decode-handoff.done').write_text(dt.datetime.now(dt.timezone.utc).isoformat()+'\n');print('updated queue resumed without restarting any GPU service',flush=True);return

if __name__=='__main__':main()
