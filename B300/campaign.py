"""Offline allocation plan, or run one resumable SGLang 0.5.6.post2 campaign step."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys

if __package__:
    from .run import deadline
    from .models import MODELS
else:
    from run import deadline
    from models import MODELS

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PAUSED = 75
# The main-suite limit is cumulative. run.py skips completed trials on resume.
STEPS = {
    f"{model}-{suffix}": (model, suites)
    for suffix, suites in (
        ("first", (("pilot", None), ("main", 1))),
        ("second", (("main", 2),)),
        ("third", (("main", 3),)),
    )
    for model in ("q235", "v3")
}
for alias, suite in (("q235", "policy"), ("q235", "scale"), ("q235", "long"), ("v3", "long")):
    STEPS[f"{alias}-{suite}"] = (alias, ((suite, None),))

for block in (1, 2, 3):
    STEPS[f"q235-prefill-{block}"] = ("q235", (("pilot", None), ("prefill", block)))

# Wall-clock targets, including any retries. Only the allocation deadline is binding.
QUEUE = (
    (4, "环境、数据、四模型元数据与预检", ()),
    (6, "q235 验收与首块", ("q235-first",)),
    (8, "v3 验收与首块", ("v3-first",)),
    (7, "v41flash 独立原生验证，尝试移植或离线回放", ("v41flash",)),
    (7, "glm53 独立原生验证，尝试移植或离线回放", ("glm53",)),
    (10, "优先单 token 正式配对，旧 main 重复暂缓", ("q235-prefill-1", "q235-prefill-2", "q235-prefill-3", "q235-second", "v3-second", "q235-third", "v3-third")),
    (4, "按剩余时间选择机制、规模与长输出实验", ("q235-policy", "q235-scale", "q235-long", "v3-long")),
    (2, "核对数据、回传脱敏汇总、停止自有服务并释放资源", ()),
)


def plan():
    hours = sum(h for h, _, _ in QUEUE)
    print(f"八卡单机预算 {hours} h（{8 * hours} GPU·h）。各阶段为目标时长，实际分配截止时间优先。")
    print("按顺序逐步执行，勿并行启动服务。所有步骤共用原始 END_UTC，遇到暂停先处理原因。")
    common = '--root "$AERO_ROOT" --until "$END_UTC"'
    print("四个检查点均固定到首次解析的官方仓库版本，先读 B300/INSTALL.md。")
    for alias, spec in MODELS.items():
        print(f"  {alias}  {spec.repo}")
    elapsed = 0
    for hours, label, steps in QUEUE:
        print(f"\n[{elapsed:02d}–{elapsed+hours:02d} h | {hours} h] {label}")
        if elapsed == 0:
            for alias in MODELS:
                print(f'python3 B300/models.py inspect --model-id {alias} --root "$AERO_ROOT"')
        for step in steps:
            if step.startswith("q235-prefill-"):
                print(f"python3 B300/campaign.py run --step {step} --session q235-prefill-01 {common}")
            elif step in STEPS:
                print(f"python3 B300/campaign.py run --step {step} {common}")
            else:
                print(f"python3 B300/modern.py run --model-id {step} {common} --session {step}-01 --prefill")
                print("  仅在独立运行环境中执行。按需追加 --ep8，旧版服务不支持该模型。")
        elapsed += hours


def run_step(args):
    model_id, suites = STEPS[args.step]
    name = args.session or f"{model_id}-01"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", name):
        raise ValueError("session must be a single safe directory name")
    root = args.root.expanduser().resolve()
    private = (root / "private").resolve()
    folder = private / name
    out = HERE / "results" / name
    if private == REPO or REPO in private.parents or folder.is_symlink() or out.is_symlink():
        raise ValueError("use private storage outside Git and regular session folders")
    deadline(args.until)
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (private / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for suite, limit in suites:
            if (folder / "STOP").exists():
                print(f"Paused by {folder / 'STOP'}", file=sys.stderr)
                return PAUSED
            cmd = [sys.executable, str(HERE / "run.py"), "run", "--suite", suite,
                   "--model-id", model_id, "--model", str(root / "models" / model_id),
                   "--run-dir", str(folder), "--preflight", str(private / f"{model_id}.strict.json"),
                   "--until", args.until, "--baselines", args.baselines]
            if limit is not None:
                cmd += ["--through-block", str(limit)]
            result = subprocess.run(cmd, cwd=REPO)
            if result.returncode:
                return result.returncode
            # run.py also returns success when it pauses at a trial boundary.
            status = json.loads((folder / "status.json").read_text())
            if status.get("action") == "paused":
                print(f"Paused, see {folder / 'status.json'}", file=sys.stderr)
                return PAUSED
            if status.get("action") != "suite_complete" or status.get("suite") != suite:
                raise RuntimeError(f"no matching completion event for {suite}")
            result = subprocess.run([sys.executable, str(HERE / "export.py"), "--run-dir",
                                     str(folder), "--out", str(out)], cwd=REPO)
            if result.returncode:
                return result.returncode
            if (folder / "STOP").exists():
                return PAUSED
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("plan", help="print the allocation plan without launching anything")
    run = actions.add_parser("run", help="run one legacy step and export each completed suite")
    run.add_argument("--step", required=True, choices=STEPS)
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--until", required=True, help="original allocation end with Z or UTC offset")
    run.add_argument("--session")
    run.add_argument("--baselines", choices=("default", "dynamic", "identity"), default="default")
    args = parser.parse_args(argv)
    if args.action == "plan":
        plan()
        return 0
    try:
        return run_step(args)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
