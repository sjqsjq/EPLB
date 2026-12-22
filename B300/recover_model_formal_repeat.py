"""Recover a fully completed repeat whose postmeasurement audit rejected its arm label."""
import argparse
import json
from pathlib import Path

import client
import engine
import run
from v3_dual_canonical import probes


def recover(root,mid,session,domain,runner_log):
    private=(root/'private').resolve();folder=private/f'{mid}-fixed-cohort-{session}';path=folder/f'{domain}-repeat'
    if (path/'done.json').exists():raise FileExistsError('Earlier finalization is already preserved')
    if f'{domain} repeat ValueError unknown method repeat' not in runner_log.read_text(errors='replace'):
        raise ValueError('Missing actual postmeasurement audit error')
    if not any(r.get('trial')==f'{domain}-repeat' and r.get('action')=='failed' and r.get('error')=='ValueError' for r in map(json.loads,(folder/'progress.jsonl').open())):
        raise ValueError('Missing original failure progress')
    stream=private/f'{mid}-fixed-formal-input-01/{domain}-4096-1024-1.jsonl';jobs,config=client.prepare(stream);config.update(concurrency=128,probes=4)
    summary=run.read(path/'summary.json');rows=client.reference_rows(path,config);native=client.reference_rows(folder/f'{domain}-identity',config)
    if summary.get('completed')!=4096 or summary.get('errors')!=0 or not summary.get('probes_match'):
        raise ValueError('Original completed client evidence not sufficient')
    if any(row['index']!=i or row['input_sha256']!=jobs[i][0]['input_sha256'] for i,row in enumerate(rows)):
        raise ValueError('Actual input order differs')
    if summary.get('reference_match_rate')!=client.agreement(rows,native):raise ValueError('Actual output agreement differs from client summary')
    stdout=json.loads((path/'client.log').read_text().strip())
    if stdout!=summary:raise ValueError('Actual client exit summary differs')
    if probes(path) is None or not (path/'server.log').exists():raise ValueError('Missing actual probes or server shutdown')
    log=(path/'server.log').read_text(errors='replace')
    if 'SIGTERM received' not in log or 'Gracefully exiting' not in log:raise ValueError('Missing original graceful service shutdown')
    audit=engine.audit(path/'server.log','identity')
    if audit['commits'] or audit['issued_pairs'] or audit['eplb_updates'] or not audit['active']:
        raise ValueError('Repeat unexpectedly changed placement')
    run.write(path/'audit.json',audit)
    recovery=dict(recovered_from='postmeasurement audit rejected method repeat',original_progress_failure_preserved=True,
                  actual_client_complete=True,actual_client_stdout_matches_summary=True,actual_graceful_shutdown=True,
                  actual_ordered_outputs=4096,actual_native_match_rate=summary['reference_match_rate'],
                  native_serial_probe_equivalence=probes(path)==probes(folder/f'{domain}-identity'))
    run.write(path/'recovery.json',recovery);run.write(path/'done.json',dict(completed=True,recovered_postmeasurement=True))
    return recovery


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--model',required=True);p.add_argument('--session',required=True);p.add_argument('--domain',choices=('prover','book'),required=True);p.add_argument('--runner-log',type=Path,required=True);a=p.parse_args();print(json.dumps(recover(a.root,a.model,a.session,a.domain,a.runner_log)))
