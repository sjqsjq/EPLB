"""Run from repository root. 'plan' is offline and never launches a server."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

if __package__:
    from .review import compare, summarize, verify_events, read_events
else:
    from review import compare, summarize, verify_events, read_events

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROVER = ROOT/"NEW_PAPER/experiments/gb200_ep4_repro/datasets/prover256.jsonl"
BOOK = ROOT/"OEPLB/benchmarks/bookcorpus_grid/short_short.jsonl"
PY = sys.executable
COMMON = dict(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_DISTRIBUTED_USE_SPLIT_GROUP="0",
              VLLM_NO_USAGE_STATS="1", HF_HUB_DISABLE_TELEMETRY="1",
              VLLM_WORKER_MULTIPROC_METHOD="spawn", HF_HUB_OFFLINE="1",
              TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
              AERO_MIN_TOKENS="32", AERO_BUDGET="300", AERO_MIN_SWAPS="8",
              AERO_STAGING_MIB="1024")


def dump(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        print(json.dumps(obj,indent=2,allow_nan=False),file=f)


def launch_args(args, method):
    cmd = [PY, "-m", "vllm.entrypoints.cli.main", "serve", str(args.model),
           "--served-model-name", "aero", "--host", "127.0.0.1", "--port", str(args.port),
           "--distributed-executor-backend", "mp", "--tensor-parallel-size", "8",
           "--pipeline-parallel-size", "1", "--data-parallel-size", "1",
           "--enable-expert-parallel", "--expert-placement-strategy", "linear",
           "--dtype", "bfloat16", "--moe-backend", "triton", "--enforce-eager",
           "--no-enable-prefix-caching", "--no-async-scheduling", "--stream-interval", "1",
           "--max-num-batched-tokens", "4096", "--max-model-len", "2048",
           "--max-num-seqs", "128", "--gpu-memory-utilization", "0.80",
           "--generation-config", "vllm", "--seed", "42"]
    if method not in {"identity","aero","eplb"}:
        raise ValueError(method)
    if method != "identity":
        cfg = dict(num_redundant_experts=16 if method=="eplb" else 0,
                   window_size=16,step_interval=64,use_async=False,
                   communicator=args.communicator)
        cmd += ["--enable-eplb","--eplb-config",json.dumps(cfg,separators=(",",":")),
                "--worker-cls","OEPLB.vllm_a800.worker.A800Worker"]
    return cmd


def matrix(stage, workload, blocks):
    methods = ["identity","aero"] if stage=="smoke" else ["identity","eplb","aero"]
    scenarios = ["single","switch"] if workload=="both" else [workload]
    if stage=="smoke":
        scenarios = ["single"]
    for b in range(blocks):
        for w in scenarios:
            offset = b % len(methods)
            yield dict(workload=w, block=b+1, order=methods[offset:]+methods[:offset])


def profile(stage):
    if stage=="smoke":
        return dict(requests=512, concurrency=64, input_len=256, output_len=8)
    return dict(requests=2048, concurrency=128, input_len=256,
                output_len=32 if stage=="mixed" else 1)


def client_args(args, out, work, probe=False):
    p = (dict(requests=4, concurrency=1, input_len=256, output_len=2) if probe
         else profile(args.stage))
    if probe:
        work = "single"
    cmd = [PY, str(HERE/"client.py"),"--base-url",f"http://127.0.0.1:{args.port}/v1",
           "--tokenizer",str(args.model),"--out",str(out),"--workload",work,"--data",str(PROVER)]
    if work=="switch":
        cmd += ["--data",str(BOOK),"--segment-size","512"]
    for k,v in p.items():
        cmd += ["--"+k.replace("_","-"),str(v)]
    return cmd


def environment():
    env = os.environ.copy()
    env.update(COMMON)
    env["PYTHONPATH"] = os.pathsep.join(filter(None,[str(ROOT),env.get("PYTHONPATH")]))
    return env


def run_task(cmd, path, env, timeout=1800):
    with path.open("x") as output:
        print("Running",path,flush=True)
        cp = subprocess.run(cmd,env=env,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,
                            timeout=timeout)
        if cp.returncode:
            raise RuntimeError(f"{path} failed ({cp.returncode}), inspect log")


def wait_api(server, port, log, timeout=1200):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited, inspect {log}")
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
            if os.environ.get("VLLM_API_KEY"):
                req.add_header("Authorization","Bearer "+os.environ["VLLM_API_KEY"])
            with opener.open(req,timeout=3) as r:
                if "aero" in [v["id"] for v in json.load(r)["data"]]:
                    return
        except (OSError,ValueError):
            pass
        time.sleep(2)
    raise TimeoutError(f"server startup exceeded {timeout}s, inspect {log}")


@contextlib.contextmanager
def service(args,cmd,env,path):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",args.port))
    logfile = path/"server.log"
    with logfile.open("x") as stream:
        child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_api(child,args.port,logfile)
            yield
        finally:
            # Only stop this invocation's private server process group.
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=100)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=30)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)


def run_one(args,work,method,path):
    path.mkdir(parents=True,exist_ok=False)
    events=path/"events"
    events.mkdir()
    env = dict(environment(), AERO_METHOD=method,AERO_EVENT_DIR=str(events))
    cmd=launch_args(args,method)
    commands={key:client_args(args,path/key,work,key!="measure")
              for key in ("before","measure","after")}
    dump(path/"commands.json",dict(server=cmd, **commands))
    print("Launching",method,work,path,flush=True)
    with service(args,cmd,env,path):
        reports = {}
        for key,client in commands.items():
            run_task(client,path/(key+".log"),env,timeout=3600)
            reports[key]=json.loads((path/key/"summary.json").read_text())
            if key=="before" and method!="identity":
                for rank in range(8):
                    observed=read_events(events,rank)
                    if not observed or observed[-1]["event"]!="warmup_complete":
                        raise RuntimeError("expected 8 serial warm-up forwards before timed requests")
            if key=="measure":
                event_report = verify_events(events,method)
                dump(path/"measured_events.json",event_report)
    result = reports["measure"]
    result.update(events=event_report,probe_before=reports["before"]["outputs_sha256"],
                  probe_after=reports["after"]["outputs_sha256"])
    dump(path/"result.json",result)
    print(method, "requests/s",round(result["requests_per_s"],3),event_report,flush=True)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["plan","smoke","prefill","mixed"])
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--out",type=Path,help="new output directory")
    p.add_argument("--port",type=int,default=18765)
    p.add_argument("--communicator",choices=["pynccl","torch_gloo"],default="pynccl")
    p.add_argument("--workload",choices=["single","switch","both"],default="both")
    p.add_argument("--blocks",type=int,default=1)
    args=p.parse_args(argv)
    if args.blocks<1 or not 1024<=args.port<=65535:
        p.error("invalid blocks or port")
    args.model=args.model.expanduser().resolve()
    stage="prefill" if args.stage=="plan" else args.stage
    cases=list(matrix(stage,args.workload,args.blocks))
    setup=dict(stage=stage,profile=profile(stage),cases=cases,env=COMMON,
               servers={m:launch_args(args,m) for m in cases[0]["order"]},
               data=[str(PROVER),str(BOOK)])
    if args.stage=="plan":
        print(json.dumps(setup,indent=2))
        return
    if args.out is None:
        p.error("specify --out NEW_DIR")
    root=args.out.expanduser().resolve()
    root.mkdir(parents=True,exist_ok=False)
    dump(root/"plan.json",setup)
    env=environment()
    def preflight(path):
        run_task([PY,str(HERE/"preflight.py"),"--model",str(args.model),
                  "--wait-idle","0" if path==root else "45",
                  "--out",str(path/"env.json")],path/"preflight.log",env,timeout=180)
    preflight(root)
    run_task([PY,"-m","torch.distributed.run","--standalone","--nproc-per-node=8",
              str(HERE/"ipc_smoke.py")],root/"ipc.log",env,timeout=600)
    if "AERO_IPC_SMOKE_PASS" not in (root/"ipc.log").read_text():
        raise RuntimeError("no successful IPC smoke result")
    results=[]
    for case in cases:
        path=root/f"{case['workload']}-{case['block']:02d}"
        path.mkdir()
        trials={}
        for method in case["order"]:
            preflight_dir=path/(method+"-check")
            preflight_dir.mkdir()
            preflight(preflight_dir)
            trials[method]=run_one(args,case["workload"],method,path/method)
        result=compare(trials)
        result.update(case)
        dump(path/"comparison.json",result)
        results.append(result)
        print("Paired gains (%)", result["throughput_gain_pct"],flush=True)
        if stage=="smoke" and not result["committed_during_measurement"]:
            raise RuntimeError("no AERO commit observed; keep results and inspect window logs")
    combined=summarize(results)
    dump(root/"summary.json",combined)
    print(json.dumps(combined,indent=2))
    if stage=="smoke":
        print("AERO_SERVICE_SMOKE_PASS")


if __name__=="__main__":
    main()
