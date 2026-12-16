"""Read-only preflight for the single-node A800 benchmark. No model is loaded."""
import argparse
import ast
import csv
import datetime as dt
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


# Only inspect the modules used by this integration, without importing vLLM.
MOE = "model_executor/layers/fused_moe/"
REQUIRED = {
    "v1/worker/gpu_worker.py": {"Worker.load_model": (), "Worker._make_model_runner": ()},
    "v1/worker/gpu_model_runner.py": {
        "GPUModelRunner.execute_model": ("scheduler_output",),
        "GPUModelRunner._prepare_inputs": ("scheduler_output", "num_scheduled_tokens"),
        "GPUModelRunner._model_forward": (),
        "GPUModelRunner.shutdown": (),
        "GPUModelRunner.eplb_step": ("is_dummy", "is_profile"),
    },
    MOE + "experts/triton_moe.py": {"TritonExperts.apply": ("topk_ids", "expert_map")},
    MOE + "fused_moe.py": {
        "_prepare_expert_assignment": ("topk_ids", "config"),
        "try_get_optimal_moe_config": ("M",),
        "invoke_fused_moe_triton_kernel": (),
    },
    "distributed/eplb/eplb_state.py": {
        "EplbState.step": ("is_dummy", "is_profile"),
        "EplbState.prepare_forward": ("num_unpadded_tokens",),
        "EplbModelState": ("physical_to_logical_map", "logical_to_physical_map",
                           "logical_replica_count", "expert_load_pass", "model"),
        "_commit_eplb_maps": ("model_state", "new_physical_to_logical_map"),
    },
    "distributed/device_communicators/cuda_wrapper.py": {
        "CudaRTLibrary." + name: () for name in
        ("cudaIpcGetMemHandle", "cudaIpcOpenMemHandle", "cudaMalloc", "cudaFree")
    },
}
MODEL_SHAPE = dict(model_type="qwen3_moe", num_hidden_layers=48, hidden_size=2048,
                   moe_intermediate_size=768, num_experts=128, num_experts_per_tok=8)
MIN_WEIGHT_BYTES = 50_000_000_000  # 30B unquantized weights take about 60 GB.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def command(*args):
    # No shell expansion, launch arguments, environment dumps or process names.
    p = subprocess.run(args, capture_output=True, text=True, timeout=30)
    require(p.returncode == 0, f"{args[0]} {args[1]} exited {p.returncode}")
    return p.stdout.strip()


def inspect_api(path, required):
    raw = path.read_bytes()
    tree = ast.parse(raw)
    result = {"sha256": hashlib.sha256(raw).hexdigest(), "symbols": {}}
    if path.name == "triton_moe.py":
        target = "_prepare_expert_assignment"
        require(any(isinstance(n, ast.ImportFrom) and (n.module or "").endswith("fused_moe")
                    and any(a.name == target and a.asname in (None, target) for a in n.names)
                    for n in tree.body), f"TritonExperts missing direct import of {target}")
        result["direct_import"] = target
    for name, fields in required.items():
        node = tree
        for item in name.split("."):
            node = next((x for x in node.body if isinstance(x, (ast.ClassDef, ast.FunctionDef,
                                                              ast.AsyncFunctionDef)) and x.name == item), None)
            require(node is not None, f"{path.name} missing {name}")
        if isinstance(node, ast.ClassDef):
            keys = [x.target.id for x in node.body if isinstance(x, ast.AnnAssign)
                    and isinstance(x.target, ast.Name)]
        else:
            args = node.args
            keys = [x.arg for x in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
        missing = sorted(set(fields) - set(keys))
        require(not missing, f"{name} missing {missing}")
        result["symbols"][name] = {"line": node.lineno, "parameters_or_fields": keys}
    return result


def check_software(report):
    versions = report["versions"] = {"python": sys.version.split()[0]}
    errors = report["errors"]
    if sys.version_info < (3, 10):
        errors.append("Python 3.10 or newer is required")
    for name in ("vllm", "torch", "triton", "aiohttp", "transformers", "numpy"):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            errors.append("missing distribution: " + name)
    if not re.fullmatch(r"0\.33\.0(?:\+[-.\w]+)?", versions.get("vllm", "")):
        errors.append("requires vLLM 0.33.0 (optionally +local)")
    spec = importlib.util.find_spec("vllm")
    require(spec is not None, "vllm not found on current Python path")
    if spec.submodule_search_locations:
        root = Path(next(iter(spec.submodule_search_locations))).resolve()
    elif spec.origin:
        root = Path(spec.origin).resolve().parent
    else:
        raise ValueError("cannot locate vLLM module root")
    if not (root / "__init__.py").is_file():
        report["warnings"].append("vllm/__init__.py source unavailable; checking submodules directly")
    report["vllm_root"] = str(root)
    sources = report["interfaces"] = {}
    for rel, required in REQUIRED.items():
        try:
            sources[rel] = inspect_api(root / rel, required)
        except (ValueError, OSError, SyntaxError) as exc:
            errors.append(f"{rel}: {exc}")


def check_model(root):
    root = root.resolve()
    cfg_raw = (root / "config.json").read_bytes()
    cfg = json.loads(cfg_raw)
    for key, value in MODEL_SHAPE.items():
        require(cfg.get(key) == value, f"expected Qwen3-30B-A3B {key}={value}")
    require(not any(cfg.get(k) for k in ("quantization_config", "compression_config",
                                        "load_in_4bit", "load_in_8bit")), "quantized checkpoint")
    dtype = cfg.get("dtype") or cfg.get("torch_dtype")
    require(not dtype or dtype in ("float16", "bfloat16", "float32", "bf16", "fp16"),
            "unsupported model dtype")
    require(any((root / f).is_file() for f in ("tokenizer.json", "tokenizer.model"))
            or all((root / f).is_file() for f in ("merges.txt", "vocab.json")), "missing local tokenizer")
    indexed_bytes = 0
    for base in ("model.safetensors", "pytorch_model.bin"):
        index = root / (base + ".index.json")
        if index.is_file():
            data = json.loads(index.read_bytes())
            indexed_bytes = int(data.get("metadata", {}).get("total_size", 0))
            files = sorted(set(data["weight_map"].values()))
            require(files and all(Path(s).name == s and s.endswith(Path(base).suffix)
                                  for s in files), "invalid weight index")
            break
        if (root / base).is_file():
            files = [base]
            break
    else:
        raise ValueError("missing HF checkpoint or shard index")
    sizes = [(root / s).stat().st_size for s in files]
    require(min(sizes) > 0 and sum(sizes) >= max(MIN_WEIGHT_BYTES, indexed_bytes),
            "empty or undersized weight files")
    return {"path": str(root), "shape": MODEL_SHAPE, "checkpoint_dtype": dtype,
            "config_sha256": hashlib.sha256(cfg_raw).hexdigest(), "weights": len(files),
            "weight_bytes": sum(sizes), "format": base}


def query(kind, fields):
    text = command("nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits")
    return [[cell.strip() for cell in row] for row in csv.reader(text.splitlines()) if row]


def check_idle(report):
    cards = {}
    for idx, uid, name, total, used, driver in query(
            "gpu", "index,uuid,name,memory.total,memory.used,driver_version"):
        cards[uid] = dict(index=int(idx), uuid=uid, name=name, total_mib=int(total),
                          used_mib=int(used), driver=driver)
    report["gpus"] = list(cards.values())
    # A800 target is a dedicated 8-GPU node. Respect a subset selected on larger hosts.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        chosen = {}
        for token in visible.split(","):
            token = token.strip()
            matches = [uid for uid, gpu in cards.items()
                       if token == str(gpu["index"]) or (token.startswith("GPU-") and uid.startswith(token))]
            require(len(matches) == 1, "unrecognized, ambiguous or MIG CUDA_VISIBLE_DEVICES entry")
            chosen[matches[0]] = cards[matches[0]]
        cards = chosen
    report["gpus"] = list(cards.values())
    require(len(cards) == 8, "need exactly 8 visible full GPUs")
    for gpu in cards.values():
        require("A800" in gpu["name"].upper() and 75000 <= gpu["total_mib"] <= 84000,
                "expected A800 80GB on every device")
    active = [{"gpu": uid, "pid": pid} for uid, pid in query("compute-apps", "gpu_uuid,pid")
              if uid in cards or uid.startswith("MIG-")]
    report["compute_processes"] = active
    require(not active, "existing compute processes detected; do not stop them")
    require(all(g["used_mib"] < 2048 for g in cards.values()), "unexpected GPU memory use (>=2048 MiB)")
    try:
        health = query("gpu", "uuid,mig.mode.current,ecc.errors.uncorrected.volatile.total,compute_mode")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        report["warnings"].append("MIG/ECC/compute-mode telemetry unavailable")
    else:
        for uid, mig, ecc, mode in health:
            if uid in cards:
                cards[uid].update(mig=mig, uncorrectable_volatile=ecc, compute_mode=mode)
                require(mig.lower() != "enabled" and mode.lower() != "prohibited", "MIG enabled or compute prohibited")
                require(not ecc.isdigit() or int(ecc) == 0, "uncorrectable volatile ECC errors")
                if not ecc.isdigit():
                    report["warnings"].append(f"GPU {cards[uid]['index']} ECC status unavailable")


def check_cuda(report):
    import torch
    report["versions"]["cuda_build"] = torch.version.cuda
    require(torch.cuda.device_count() == 8, "PyTorch must see eight CUDA GPUs")
    require(torch.distributed.is_nccl_available(), "NCCL unavailable")
    require(torch.distributed.is_gloo_available(), "Gloo unavailable for CUDA IPC metadata")
    devices = [torch.cuda.get_device_properties(i) for i in range(8)]
    require(all("A800" in dev.name and dev.major == 8 and dev.total_memory >= 75000 * 1024**2
                for dev in devices), "CUDA did not expose eight full A800 devices")
    # UUIDs avoid assuming CUDA ordinals always match nvidia-smi indices.
    expected = {gpu["uuid"].lower().removeprefix("gpu-") for gpu in report["gpus"]}
    observed = [str(getattr(dev, "uuid", "")).lower().removeprefix("gpu-") for dev in devices]
    if all(re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", v) for v in observed):
        require(set(observed) == expected, "CUDA and nvidia-smi GPU selection disagree")
        report["cuda_uuid_order"] = observed
    else:
        report["warnings"].append("CUDA ordinal-to-UUID mapping unavailable")
    missing = [[i, j] for i in range(8) for j in range(8)
               if i != j and not torch.cuda.can_device_access_peer(i, j)]
    report["missing_peer_links"] = missing
    require(not missing, "CUDA IPC needs peer access between all selected devices")


def wait_idle(report, seconds):
    """Allow the preceding process group to finish releasing its GPU contexts."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            check_idle(report)
            return
        except ValueError as exc:
            if (time.monotonic() >= deadline or not str(exc).startswith(
                    ("existing compute processes", "unexpected GPU memory"))):
                raise
            time.sleep(2)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="local Hugging Face model directory; omit for environment only")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait-idle", type=int, default=0)
    args = p.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        output = args.out.open("x", encoding="utf-8")
    except FileExistsError:
        p.error("output already exists; choose a new output path")
    with output:
        report = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(), "errors": [], "warnings": [],
                  "model_requested": args.model is not None, "model": None, "ok": False}
        for key, cmd in [("git_sha", ("git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD")),
                         ("topology", ("nvidia-smi", "topo", "-m"))]:
            try:
                report[key] = command(*cmd)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                report["warnings"].append(f"{key} unavailable")
        idle = False
        for name, action in [("software", check_software), ("model", check_model),
                             ("GPUs", lambda result: wait_idle(result, args.wait_idle)),
                             ("CUDA", check_cuda)]:
            try:
                if name == "model":
                    if args.model is not None:
                        report["model"] = action(args.model)
                elif name == "CUDA" and not idle:
                    continue
                else:
                    action(report)
                if name == "GPUs":
                    idle = True
            except Exception as exc:
                report["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
                if name == "GPUs":
                    idle = False
        report["ok"] = not report["errors"]
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    for msg in report["warnings"]:
        print("WARN", msg, file=sys.stderr)
    for msg in report["errors"]:
        print("FAIL", msg, file=sys.stderr)
    print("PASS" if report["ok"] else "FAILED", "environment only" if not args.model else "environment and model", args.out)
    return int(not report["ok"])


if __name__ == "__main__":
    sys.exit(main())
