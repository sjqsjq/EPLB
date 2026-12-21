"""Verify Qwen Prefill/Decode expert histograms on three frozen task batches."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import subprocess
import time
from urllib.request import Request, ProxyHandler, build_opener

import numpy as np

if __package__:
    from . import engine, patch_route_recorder, run
else:
    import engine, patch_route_recorder, run


TASKS = ("arc-c", "obqa", "gsm8k")
LAYERS, EXPERTS, TOPK = 94, 128, 8


def prepare(private, model, count):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prepared = {}
    for task in TASKS:
        meta = run.read(private / "pd-dataset-cache" / (task + ".json"))
        path = Path(meta["path"])
        if run.sha(path) != meta["sha256"]:
            raise ValueError("Dataset file has changed")
        table = pq.read_table(path)
        if table.num_rows != meta["rows"] or count > table.num_rows:
            raise ValueError("Dataset row count")
        selected = [i * table.num_rows // count for i in range(count)]
        jobs = []
        for row in table.take(selected).to_pylist():
            text = row.get("question", row.get("question_stem"))
            if "choices" in row:
                choices = row["choices"]
                text += "\n" + "\n".join(f"{a}. {b}" for a, b in zip(choices["label"], choices["text"]))
                text += "\nChoose the best answer and explain."
            else:
                text += "\nSolve the problem and explain your reasoning."
            ids = tokenizer.apply_chat_template([{"role":"user","content":text}],
                                                tokenize=True, add_generation_prompt=True)
            if not isinstance(ids,list) or not ids or len(ids)>1024:
                raise ValueError("Unexpected native prompt")
            jobs.append(ids)
        public = {k:meta[k] for k in ("repo","revision","file","rows","sha256")}
        public.update(count=count,selection="evenly spaced row indices from test, beginning at row 0",
                      prompt_tokens=sum(map(len,jobs)),
                      workload_sha256=hashlib.sha256(json.dumps(jobs,separators=(",",":")).encode()).hexdigest())
        prepared[task] = (jobs,public)
    return prepared


def post(http, url, body=None, timeout=120):
    payload = b"" if body is None else json.dumps(body).encode()
    req = Request(url,data=payload,headers={"Content-Type":"application/json"},method="POST")
    with http.open(req,timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError("Recorder or generation request failed")
        content=response.read()
    return json.loads(content) if body is not None else None


def read_counts(dumps, prompt_tokens, count):
    import torch
    expected = torch.arange(EXPERTS).expand(LAYERS,-1)
    ranks = {}
    modes = {"EXTEND":"prefill","DECODE":"decode"}
    totals = {name:np.zeros((LAYERS,EXPERTS),dtype=np.int64) for name in modes.values()}
    tokens = {name:0 for name in modes.values()}
    forwards = {name:set() for name in modes.values()}
    for path in dumps:
        dump = torch.load(path,map_location="cpu",weights_only=True)
        if not torch.equal(dump["last_physical_to_logical_map"].long(),expected):
            raise ValueError("Nontrivial Identity placement")
        rows = dump["records"]
        if not rows:
            raise ValueError("No rank records")
        rank = int(rows[0]["rank"])
        if rank in ranks or rank not in range(8):
            raise ValueError("Unexpected rank")
        ids=[]
        for row in rows:
            fid = int(row["forward_pass_id"])
            if row["rank"]!=rank or row["gatherer_key"]!="primary" or (ids and fid<=ids[-1]):
                raise ValueError("Nonconsecutive record order")
            ids.append(fid)
            n=int(row["capture_tokens"])
            raw=row["global_physical_count"].long()
            if (raw.shape!=expected.shape or n<0 or (raw<0).any() or (raw>n).any()
                    or not torch.all(raw.sum(1)==n*TOPK)):
                raise ValueError(f"Invalid real top-k counts at {fid}, rank {rank}, mode {row['capture_mode']}, tokens {n}")
            mode=row["capture_mode"]
            if mode=="IDLE":
                if n:
                    raise ValueError("Idle rank has real tokens")
                continue
            if mode not in modes:
                raise ValueError(f"Unsupported stage {mode}")
            if mode=="EXTEND" and int(row["capture_extend_tokens"])!=n:
                raise ValueError("Mixed Prefill forward")
            if not n:
                continue
            name=modes[mode]
            totals[name]+=raw.numpy()
            tokens[name]+=n
            forwards[name].add(fid)
        ranks[rank]=ids
    if set(ranks)!=set(range(8)) or any(v!=ranks[0] for v in ranks.values()):
        raise ValueError("Missing or unequal forward IDs across ranks")
    if tokens!={"prefill":prompt_tokens,"decode":count*63}:
        raise ValueError(f"Observed stage token totals {tokens} differ from expected prefill {prompt_tokens}, decode {count*63}")
    return totals,tokens,{stage:len(ids) for stage,ids in forwards.items()}


def summarize(task, totals, tokens, forwards, meta):
    from scipy.stats import spearmanr
    rows=[]
    for layer,(p,d) in enumerate(zip(totals["prefill"],totals["decode"])):
        if p.sum()!=tokens["prefill"]*TOPK or d.sum()!=tokens["decode"]*TOPK:
            raise ValueError("Incomplete layer counts")
        rho=float(spearmanr(p,d).statistic)
        if not np.isfinite(rho):
            raise ValueError(f"Undefined Spearman coefficient in {task} layer {layer}")
        rows.append(dict(task=task,layer=layer,prefill_topk_items=int(p.sum()),
                         decode_topk_items=int(d.sum()),prefill_active_experts=int((p>0).sum()),
                         decode_active_experts=int((d>0).sum()),spearman=rho))
    coeffs=[r["spearman"] for r in rows]
    return rows,dict(task=task,count=meta["count"],prefill_tokens=tokens["prefill"],
                     decode_tokens=tokens["decode"],actual_output_tokens=meta["count"]*64,
                     prefill_forwards=forwards["prefill"],decode_forwards=forwards["decode"],
                     layers=len(rows),mean_spearman=float(np.mean(coeffs)),
                     median_spearman=float(np.median(coeffs)),min_spearman=min(coeffs),
                     max_spearman=max(coeffs),source_repo=meta["repo"],
                     source_revision=meta["revision"],source_sha256=meta["sha256"],
                     workload_sha256=meta["workload_sha256"])


def write_csv(dest, rows):
    with dest.open("x",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def execute(args, folder, limit):
    root=args.root.resolve()
    private=root/"private"
    reference=run.read(private/"q235-prefill-01/manifest.json")
    if reference["end"]!=limit:
        raise ValueError("Changed deadline")
    run.check_pilot(private/"q235-prefill-01")
    model=Path(reference["config"]["model"])
    tasks=prepare(private,model,args.count)
    source=root/"runtime"/folder.name
    shutil.copytree(root/"runtime/python/sglang",source/"sglang",ignore=shutil.ignore_patterns("__pycache__"))
    patch_route_recorder.patch(source/"sglang")
    cmd,env=engine.build(str(model),"identity",8,args.port,model_id="q235")
    cmd += ["--expert-distribution-recorder-mode","per_pass","--disable-overlap-schedule",
            "--chunked-prefill-size","16384","--max-running-requests","128"]
    recorder=folder/"recorder"
    recorder.mkdir()
    env.update(PYTHONPATH=str(source)+os.pathsep+os.environ["PYTHONPATH"],
               SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=str(recorder))
    run.write(folder/"manifest.json",dict(model_revision=reference["config"]["index"]["revision"],
        tasks={task:meta for task,(_,meta) in tasks.items()},
        recorder_sha256=run.sha(source/"sglang/srt/eplb/expert_distribution.py"),
        code_sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=run.ROOT,text=True).strip()))
    run.write(folder/"launch.json",dict(argv=cmd,overrides=env))
    url=f"http://127.0.0.1:{args.port}"
    http=build_opener(ProxyHandler({}))
    log=folder/"server.log"
    run.event(folder,"starting")
    with log.open("wb") as fp:
        proc=subprocess.Popen(cmd,env={**os.environ,**env},stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            run.ready(proc,url,model,log,min(limit-7200,time.time()+420))
            for task,(jobs,meta) in tasks.items():
                dest=folder/task
                dest.mkdir()
                run.event(folder,"capturing",trial=task)
                run.write(dest/"input.json",jobs)
                if list(recorder.glob("*.pt")):
                    raise ValueError("Unexpected existing recorder dumps")
                post(http,url+"/start_expert_distribution_record")
                response=post(http,url+"/generate",dict(input_ids=jobs,stream=False,
                    sampling_params=dict(temperature=0,ignore_eos=True,max_new_tokens=64)),timeout=300)
                run.write(dest/"response.json",response)
                if not isinstance(response,list) or len(response)!=len(jobs):
                    raise ValueError("Incomplete generate response")
                for ids,res in zip(jobs,response):
                    metrics=res["meta_info"]
                    if (metrics["prompt_tokens"]!=len(ids) or metrics["completion_tokens"]!=64
                            or metrics.get("cached_tokens",0) or len(res["output_ids"])!=64):
                        raise ValueError("Wrong prompt, actual output length or cache")
                post(http,url+"/stop_expert_distribution_record")
                post(http,url+"/dump_expert_distribution_record")
                captures=sorted(recorder.glob("*.pt"))
                if len(captures)!=8:
                    raise ValueError("Expected eight rank dumps")
                captures=[Path(shutil.move(p,dest/p.name)) for p in captures]
                totals,tokens,forwards=read_counts(captures,meta["prompt_tokens"],len(jobs))
                np.savez(dest/"counts.npz",**totals)
                rows,summary=summarize(task,totals,tokens,forwards,meta)
                write_csv(dest/"windows.csv",rows)
                write_csv(dest/"summary.csv",[summary])
                run.event(folder,"task_complete",trial=task)
        finally:
            run.stop(proc)
    run.event(folder,"suite_complete")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--session",default="q235-pd-short-01")
    p.add_argument("--until",required=True)
    p.add_argument("--port",type=int,default=31082)
    p.add_argument("--count",type=int,default=32)
    args=p.parse_args()
    if not args.session.startswith("q235-pd-short-") or Path(args.session).name!=args.session:
        raise ValueError("Require new private Qwen diagnostic session")
    limit=run.deadline(args.until)
    if limit-time.time()<8100:
        raise TimeoutError("Check original deadline")
    os.umask(0o077)
    signal.signal(signal.SIGTERM,lambda *_: sys.exit(143))
    with (args.root/"private/.campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder=args.root/"private"/args.session
        folder.mkdir()
        try:
            execute(args,folder,limit)
        except BaseException as exc:
            run.event(folder,"failed",error=type(exc).__name__)
            raise
