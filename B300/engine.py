"""SGLang 0.5.6.post2 plus the repository AERO patch, single-node FP8.

The caller owns GPU visibility, readiness and server lifetime. One log file
must cover exactly one server start. This module has no GPU dependencies.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys

if __package__:
    from .models import MODELS, infer_model_id
else:
    from models import MODELS, infer_model_id

METHODS = ("identity", "aero", "eplb", "static")


def _profile(layers: int, experts: int) -> str:
    """Accept logical counts only. SGLang derives a fresh map for the given EP."""
    path = Path(os.environ.get("B300_STATIC_PROFILE", "")).expanduser()
    if path.suffix != ".json" or not path.is_file():
        raise ValueError("static needs B300_STATIC_PROFILE=<held-out logical_count.json>")
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("logical_count") if isinstance(data, dict) else None
    if (not isinstance(rows, list) or len(rows) != layers or
            "physical_to_logical_map" in data or any(
                not isinstance(row, list) or len(row) != experts or
                not all(type(n) in (int, float) and math.isfinite(n) and n >= 0
                        for n in row) or not any(row) for row in rows)):
        raise ValueError(f"expected nonempty logical_count rows of shape {layers} x {experts}")
    return str(path.resolve())


def build(model: str, method: str, ep: int, port: int, model_id=None) -> tuple[list[str], dict[str, str]]:
    """Return argv and env overrides. No model downloads or machine mutations."""
    if method not in METHODS or ep not in (4, 8):
        raise ValueError(f"expected one of {METHODS} and EP 4 or 8")
    if not model or not 1 <= port <= 65535:
        raise ValueError("expected a local model path and a valid TCP port")
    path = Path(model).expanduser()
    # Permit a CPU-only dry run before the model has been downloaded.
    if (path / "config.json").is_file():
        model_id = infer_model_id(json.loads((path / "config.json").read_text()), model_id)
    model_id = model_id or "q235"
    if model_id not in ("q235", "v3"):
        raise ValueError("This model needs the isolated modern runtime in NEW_MODELS.md")
    if model_id == "v3" and (ep != 8 or method == "static"):
        raise ValueError("V3 requires EP8 and has no independent static profile")
    layers, experts = MODELS[model_id].layers, MODELS[model_id].experts
    redundant = 16 if method in ("eplb", "static") else 0
    if (experts + redundant) % ep:
        raise ValueError("physical expert count must be divisible by EP size")

    size = str(ep)
    argv = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", str(path), "--host", "127.0.0.1", "--port", str(port),
        "--tp-size", size, "--dp-size", size, "--ep-size", size, "--pp-size", "1",
        "--enable-dp-attention", "--moe-a2a-backend", "deepep",
        "--deepep-mode", "normal", "--moe-runner-backend", "deep_gemm",
        "--dtype", "bfloat16", "--quantization", "fp8",
        "--mem-fraction-static", "0.8", "--disable-radix-cache", "--disable-cuda-graph",
        "--watchdog-timeout", "600", "--random-seed", "42", "--log-level", "info",
        "--ep-num-redundant-experts", str(redundant),
    ]
    if model_id == "v3":
        argv.append("--disable-shared-experts-fusion")
    env = {
        "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "SGLANG_ENABLE_JIT_DEEPGEMM": "1", "SGLANG_SCHEDULER_SKIP_ALL_GATHER": "0",
        "SGLANG_CUTLASS_MOE": "0", "SGLANG_DEEPEP_BF16_DISPATCH": "0",
        "NCCL_IB_DISABLE": "1", "NCCL_P2P_LEVEL": "NVL",
        "NVSHMEM_REMOTE_TRANSPORT": "none", "NVSHMEM_IB_ENABLE_IBGDA": "0",
    }
    if method == "aero":
        staging = int(os.environ.get("B300_STAGING_MIB", "4096"))
        if staging <= 0:
            raise ValueError("B300_STAGING_MIB must be positive")
        argv += ["--enable-aero", "--pb-oeplb-padding-mode", "padded",
                 "--pb-oeplb-max-total-ops", "300", "--pb-oeplb-min-swap-ops", "8",
                 "--pb-oeplb-min-record-tokens", "32",
                 "--pb-oeplb-migration-staging-mib", str(staging)]
        env.update(AERO_REGULAR_WINDOW="16", AERO_RECOVERY_WINDOW="8")
    elif method == "eplb":
        # Same interval and history as the archived GB200 reference. SGLang
        # requires the recorder's rolling buffer to fit within the interval.
        argv += ["--enable-eplb", "--eplb-rebalance-num-iterations", "100",
                 "--expert-distribution-recorder-buffer-size", "32"]
    elif method == "static":
        argv += ["--init-expert-location", _profile(layers, experts)]
    return argv, env


_WINDOW = re.compile(
    r"\[AERO\] window=(\d+) samples=(\d+) state=(\w+) change=\S+ headroom=\S+ "
    r"steps=(\d+) checks=(\d+) swaps=(\d+)")
_MIN_SWAPS = re.compile(r"\[AERO\] TRACK: window=.*?min_swaps=(\d+)")
_ISSUE = re.compile(r"\[PB-OEPLB\] window#(\d+): issued (\d+) swap\(s\)")
_COMMIT = re.compile(
    r"\[PB-OEPLB\] (\d+) swap\(s\) done \(([\d.]+)ms\) \| total=(\d+) \| stage\+commit host time")
_RANK = re.compile(r"\bEP(\d+)(?: PID\d+)?\]")
_SKIP = re.compile(r"skipping plan: staging needs (\d+) bytes/rank")
_ALIGN = re.compile(r"planner work metric: fixed \(mode=padded, alignment=(\d+)\)")


def audit(log_path, method: str) -> dict:
    """Summarize one whole server log, including probes and warmup if present.

    Window lines come from EP0. Each worker logs the same migration, so use
    EP0 only, keyed by window for issues and cumulative pair count for commits.
    host_ms sums rounded EP0 staging + commit host durations, not GPU time,
    critical-path delay, network time, or actual bytes moved.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    warnings = []
    verified = {}
    states = {}
    windows, issued, committed = {}, {}, {}
    ready = track = native = static = identity = False
    alignment = skips = need = eplb_updates = 0
    min_swaps = None
    bad_precision = raw_fallback = False
    with Path(log_path).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if "server_args=ServerArgs(" in line:
                identity = all(key in line for key in (
                    "enable_eplb=False", "enable_pb_oeplb=False",
                    "ep_num_redundant_experts=0", "init_expert_location='trivial'"))
            ready |= "The server is fired up and ready to roll!" in line
            bad_precision |= "scale_fmt of checkpoint is not ue8m0" in line
            raw_fallback |= "using raw counts:" in line
            rank = _RANK.search(line)
            if match := re.search(r"\[B300\] static map verified rank=([0-7]) sha=([a-f0-9]{64})", line):
                if not rank or rank[1] != match[1] or match[1] in verified:
                    raise ValueError("Inconsistent static placement evidence")
                verified[match[1]] = match[2]
            if rank and int(rank[1]) != 0:
                continue
            track |= "[AERO] TRACK: window=" in line
            native |= "[EPLBManager] system started," in line
            static |= "init_expert_location from init_by_eplb" in line
            eplb_updates += int("[EPLBManager] rebalance end" in line)
            if m := _MIN_SWAPS.search(line):
                min_swaps = int(m[1])
            elif m := _ALIGN.search(line):
                alignment = int(m[1])
            elif m := _WINDOW.search(line):
                windows[int(m[1])] = (int(m[2]), m[3], int(m[4]), int(m[5]), int(m[6]))
            elif m := _ISSUE.search(line):
                issued[int(m[1])] = int(m[2])
            elif m := _COMMIT.search(line):
                committed[int(m[3])] = (int(m[1]), float(m[2]))
            elif m := _SKIP.search(line):
                need = max(need, int(m[1]))
                skips += 1
            elif "staging allocation failed; retaining placement" in line:
                skips += 1

    for _, state, *_ in windows.values():
        states[state] = states.get(state, 0) + 1
    samples = sum(w[0] for w in windows.values())
    static |= len(verified)==8 and len(set(verified.values()))==1
    active = {
        "identity": ready and identity and not (track or native or static),
        "aero": track and alignment > 1 and samples > 0 and not raw_fallback,
        "eplb": native,
        "static": static and not native,
    }[method]
    if not active:
        warnings.append("missing runtime evidence for selected method")
    if bad_precision:
        warnings.append("checkpoint scale format warning; check output agreement")
    if method == "eplb" and not eplb_updates:
        warnings.append("no completed native EPLB rebalance observed")
    if method == "aero" and not committed:
        warnings.append("no committed migration observed")
    if skips:
        warnings.append("migration staging was skipped")
    committed_pairs = sum(item[0] for item in committed.values())
    if committed_pairs != max(committed, default=0):
        warnings.append("commit lines missing or inconsistent with cumulative total")
    if sum(issued.values()) != committed_pairs:
        warnings.append("issued and committed pair counts differ; check pending transfers")
    outcome = None
    if method == "aero":
        if not active:
            outcome = "inactive"
        elif (sum(issued.values()) != committed_pairs or len(issued) != len(committed)
              or committed_pairs != max(committed, default=0)):
            outcome = "unconfirmed"
        elif committed_pairs:
            outcome = "committed_with_skips" if skips else "committed"
        elif skips:
            outcome = "staging_skipped"
        elif (min_swaps and sorted(windows) == list(range(1, len(windows)+1))
              and all(w[4] < min_swaps for w in windows.values())):
            # The controller never calls begin() below its logged per-window threshold.
            outcome = "policy_noop"
        else:
            outcome = "unconfirmed"
    return {
        "migration_outcome": outcome,
        "active": active, "windows": len(windows), "states": states,
        "alignment": alignment or None, "sampled_forwards": samples,
        "searches": sum(w[2] > 0 for w in windows.values()),
        "candidate_checks": sum(w[3] for w in windows.values()),
        "planned_pairs": sum(w[4] for w in windows.values()),
        "issued_plans": len(issued), "issued_pairs": sum(issued.values()),
        "commits": len(committed), "committed_pairs": committed_pairs,
        "host_ms": round(sum(item[1] for item in committed.values()), 1),
        "staging_skips": skips, "max_skipped_required_mib": math.ceil(need / 2**20),
        "eplb_updates": eplb_updates, "warnings": warnings,
    }
