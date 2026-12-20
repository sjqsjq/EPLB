"""Read-only host inventory or strict in-image checks. The JSON is private."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

if __package__:
    from .models import MODELS, check_model
else:
    from models import MODELS, check_model

REPO = Path(__file__).resolve().parents[1]
VERSION = "0.5.6.post2"
HOOKS = {
    "server_args.py": ("--enable-aero",),
    "model_executor/model_runner.py": (
        "on_forward_pass_start(forward_batch)", "on_forward_pass_end(forward_batch)",
    ),
    "layers/moe/topk.py": ("record_next_layer(topk_ids, layer_id=",),
    "layers/moe/token_dispatcher/deepep.py": ("expert_alignment=normal_expert_alignment()",),
    "models/qwen3_moe.py": ("def routed_experts_weights_of_layer(self):",
                            "Read the live expert tensors"),
}


def run(*cmd):
    try:
        proc = subprocess.run(cmd, timeout=15, text=True, capture_output=True)
        return {"rc": proc.returncode, "output": (proc.stdout or proc.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"rc": -1, "output": str(exc)}


def inventory(out):
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arch": platform.machine(), "python": sys.version,
        "git": run("git", "-C", str(REPO), "rev-parse", "HEAD"),
        "tools": {name: shutil.which(name) for name in
                  ("docker", "podman", "nerdctl", "apptainer", "singularity", "nvcc")},
        "gpu": run("nvidia-smi", "--query-gpu=index,name,driver_version,compute_cap,"
                   "pci.device_id,pci.sub_device_id,memory.total", "--format=csv"),
        "topology": run("nvidia-smi", "topo", "-m"),
        "compiler": run("nvcc", "--version"),
        "filesystems": {str(p): {"free_bytes": shutil.disk_usage(p).free,
                                 "writable": os.access(p, os.W_OK)}
                        for p in (out.parent, Path("/dev/shm"), Path("/ssd/1"),
                                  Path("/home/admin")) if p.is_dir()},
    }


def source_audit(package, source):
    """Detect a stale overlay or accidentally imported upstream package."""
    root = package / "srt"
    files = []
    for path, markers in HOOKS.items():
        text = (root / path).read_text()
        if not all(s in text for s in markers):
            raise ValueError(f"AERO hook missing in {path}")
        files.append(root / path)
    for src in sorted(source.glob("*.py")):
        installed = root / "managers/pb_oeplb" / src.name
        if installed.read_bytes() != src.read_bytes():
            raise ValueError(f"outdated placement manager: {src.name}")
        files.append(installed)
    if len(files) == len(HOOKS):
        raise ValueError("OEPLB/src is empty")
    return {str(f.relative_to(package)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files}


def check_devices(capabilities):
    if len(capabilities) != 8 or any(tuple(cap) != (10, 3) for cap in capabilities):
        raise RuntimeError("expected eight visible SM 10.3 GPUs, verify allocation before running")


def strict_checks(report):
    spec = MODELS[(report.get("model") or {}).get("model_id", "q235")]
    if not spec.legacy_supported:
        raise ValueError(f"{spec.repo} requires a separate runtime, not SGLang {VERSION}")
    from importlib import metadata

    import torch
    import sglang
    if sglang.__version__ != VERSION or torch.__version__.split("+")[0] != "2.9.1":
        raise RuntimeError("expected SGLang 0.5.6.post2 and torch 2.9.1")
    package = Path(sglang.__file__).resolve().parent
    report["active_sglang"] = str(package)
    report["source_sha256"] = source_audit(package, REPO / "OEPLB/src")
    report["versions"] = dict(sglang=sglang.__version__, torch=torch.__version__,
                              cuda=torch.version.cuda, **{"sgl-kernel": metadata.version("sgl-kernel")})
    for name in ("transformers", "flashinfer-python", "flashinfer-cubin", "triton"):
        report["versions"][name] = metadata.version(name)
    if report["versions"]["sgl-kernel"].split("+")[0] != "0.3.19":
        raise RuntimeError("expected sgl-kernel 0.3.19")
    if not torch.cuda.is_available() or report["compiler"]["rc"]:
        raise RuntimeError("CUDA and nvcc are required for the GPU/JIT probes")
    caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    report["compute_capabilities"] = caps
    check_devices(caps)
    if not (torch.distributed.is_gloo_available() and torch.distributed.is_nccl_available()):
        raise RuntimeError("both Gloo and NCCL are required")
    report["unreachable_peers"] = [
        [i, j] for i in range(8) for j in range(8)
        if i != j and not torch.cuda.can_device_access_peer(i, j)]
    if report["unreachable_peers"]:
        raise RuntimeError("CUDA peer access incomplete")
    from sglang.srt.managers.pb_oeplb.async_swapper import _IpcRuntime
    _IpcRuntime()  # ABI check only. The torchrun test in INSTALL.md exercises peer transfers.
    import deep_ep
    import deep_gemm
    from sglang.srt.layers.moe.token_dispatcher.deepep import normal_expert_alignment, use_deepep

    report["modules"] = {m.__name__: str(m.__file__) for m in (deep_ep, deep_gemm)}
    if not use_deepep or not hasattr(deep_ep, "Buffer"):
        raise RuntimeError("DeepEP Buffer API missing")
    alignment = normal_expert_alignment()
    report["dispatch_alignment"] = alignment
    if alignment <= 1:
        raise RuntimeError("DeepGEMM JIT disabled or dispatch padding not detected")
    # Exercise the serving version's contiguous grouped API on GPU 0. Different
    # weights in each group make an ignored m_indices vector observable.
    # The FP8 smoke probe uses the selected routed-FFN geometry. It does not
    # prove shared expert isolation, routing correctness or migration.
    k, n, groups = spec.hidden, 2 * spec.intermediate, 2
    report["grouped_fp8_geometry"] = {"K": k, "N": n, "groups": groups}
    m = groups * alignment
    def ones(*shape):
        return torch.ones(shape, dtype=torch.float32, device="cuda")
    lhs = ones(m, k).to(torch.float8_e4m3fn)
    rhs = ones(groups, n, k)
    rhs[1].mul_(-1)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(groups, dtype=torch.int32, device="cuda").repeat_interleave(alignment)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (lhs, ones(m, k // 128)), (rhs.to(lhs.dtype), ones(groups, n // 128, k // 128)),
        out, m_indices=ids)
    torch.cuda.synchronize()
    if not (torch.all(out[:alignment] == k) and torch.all(out[alignment:] == -k)):
        raise RuntimeError("FP8 grouped GEMM returned unexpected results")
    report["grouped_fp8_probe"] = "ok"

    # The grouped GEMM runs via DeepGEMM JIT. It cannot detect a missing
    # SM 10.3 image in the separate sgl-kernel library used by model layers.
    import sgl_kernel
    from triton import knobs

    report["modules"]["sgl_kernel"] = str(sgl_kernel.__file__)
    report["triton_ptxas"] = {"path": knobs.nvidia.ptxas.path,
                              "version": knobs.nvidia.ptxas.version}
    x = torch.ones((2, spec.hidden), dtype=torch.bfloat16, device="cuda")
    x[1].mul_(-1)
    weight = torch.ones(spec.hidden, dtype=x.dtype, device=x.device)
    normalized = sgl_kernel.rmsnorm(x, weight, 1e-6)
    torch.cuda.synchronize()
    torch.testing.assert_close(normalized, x, rtol=0, atol=0)
    report["native_rmsnorm_probe"] = "ok"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--strict", action="store_true", help="inside the eight-GPU allocation only")
    parser.add_argument("--model", type=Path, help="also check local model metadata and shards")
    parser.add_argument("--model-id", choices=MODELS, help="expected B300 checkpoint alias")
    args = parser.parse_args(argv)
    if args.model_id and not args.model:
        parser.error("--model-id requires --model")
    out = args.out.expanduser().resolve()
    if out == REPO or REPO in out.parents:
        parser.error("write the private inventory outside the Git checkout")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = inventory(out)
    report["strict"] = args.strict
    try:
        if args.model:
            report["model"] = check_model(args.model, args.model_id)
            if args.strict and not report["model"]["revision"]:
                raise ValueError("strict model checks require a models.py fetch pin")
        if args.strict:
            strict_checks(report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["status"] = ("failed" if "error" in report else
                        "passed" if args.strict else "inventory_only")
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    os.replace(f.name, out)
    print(f"{report['status']} (private inventory: {out})")
    return int("error" in report)


if __name__ == "__main__":
    raise SystemExit(main())
