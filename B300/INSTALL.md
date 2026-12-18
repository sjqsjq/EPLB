# B300 远端安装与验收

所有命令在容器里的仓库根目录用 Bash 执行。设备分配开始即计时，48 小时含安装与归档。这里给出的镜像、补丁和自检需要在目标节点验收，本地解包测试不代表八卡已经跑通。

## 1. 让平台启动一个八卡环境

镜像是装好用户态依赖的文件系统。平台可以代拉镜像、分配 GPU、挂载 SSD，再交付一个终端。自管 Docker 则由机器管理员在宿主机配置 Docker Engine、NVIDIA Container Toolkit、GPU 可见性和挂载。两条路径能用同一份镜像。模型权重需单独下载，GPU 驱动由宿主机提供。

本轮优先使用平台交付的容器，不需要在里面装 Docker。若平台只能提供裸机，先让管理员按 [NVIDIA 的容器运行时指南](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) 配好系统。实验 agent 无需改驱动、重启服务或使用特权容器。

- [官方镜像清单](https://hub.docker.com/layers/lmsysorg/sglang/v0.5.6.post2/images/sha256-8c5dd4028551e5bf228551d1656cada22d9686408c7cdbbe1948aecd95a99010) 为 `lmsysorg/sglang:v0.5.6.post2`，架构 linux/amd64。按清单摘要拉取可固定同一构建。
- 镜像引用为 `lmsysorg/sglang@sha256:8c5dd4028551e5bf228551d1656cada22d9686408c7cdbbe1948aecd95a99010`。平台只接受标签时，记录实际解析的摘要。如有差异，先核对构建和依赖。
- [该版本的 Dockerfile](https://github.com/sgl-project/sglang/blob/v0.5.6.post2/docker/Dockerfile) 默认使用 CUDA 12.9.1，包含针对 SM 10.3 的 DeepEP 编译配置。宿主机 `nvidia-smi` 的 CUDA 字段不能代替镜像内 `nvcc` 和 PyTorch 的实测版本。
- 单容器可见八卡，保留 P2P、共享内存（建议 64 GiB）、本机多进程通信和持久 SSD，供八个进程使用。不需要公开推理端口。建议至少 600 GiB 可用，确认平台配额与重启后的持久性。镜像层也不能挤爆系统盘。

## 2. 建立工作目录并采集私有环境信息

如果容器挂载路径不同，仅替换下面第一行。例如对接人提供的是可写持久目录 `/home/admin`，可用 `/home/admin/aero-b300`。仓库也放在持久卷上，但工作目录不要放入仓库。

```bash
export AERO_ROOT="/ssd/1/$(id -un)/aero-b300"
set -eu -o pipefail
umask 077
mkdir -p "$AERO_ROOT"/{private,runtime,models,cache,tmp}
df -h "$AERO_ROOT" /dev/shm
cat > "$AERO_ROOT/env.sh" <<'ENV'
export MODEL="$AERO_ROOT/models/Qwen3-235B-A22B-FP8"
export PYTHONPATH="$AERO_ROOT/runtime/python"
export PYTHONNOUSERSITE=1
export HF_HOME="$AERO_ROOT/cache/hf"
export PIP_CACHE_DIR="$AERO_ROOT/cache/pip"
export TMPDIR="$AERO_ROOT/tmp"
export TRITON_CACHE_DIR="$AERO_ROOT/cache/triton"
export TORCH_EXTENSIONS_DIR="$AERO_ROOT/cache/extensions"
export DG_JIT_CACHE_DIR="$AERO_ROOT/cache/deepgemm"
export SGLANG_ENABLE_JIT_DEEPGEMM=1
ENV
source "$AERO_ROOT/env.sh"
python3 B300/preflight.py --out "$AERO_ROOT/private/host.json"
git rev-parse HEAD > "$AERO_ROOT/private/code.sha"
```

每次重开终端都要先设置同一个 `AERO_ROOT` 再执行 `source "$AERO_ROOT/env.sh"`。普通采集只记录状态，不代表通过验收。审查私有清单中的 GPU 数、设备能力、拓扑、驱动、编译器和文件系统。物理型号以平台证明和硬件清单为准，不能仅凭显存或计算能力推断。遇到不一致保留原始记录，先核实再用于论文。不要把主机清单、访问令牌或原始日志推到 Git。

## 3. 在镜像里接入当前分支的 AERO

镜像提供 torch、sgl-kernel、DeepEP 等依赖。使用 [PyPI 的 0.5.6.post2 wheel](https://pypi.org/pypi/sglang/0.5.6.post2/json) 单独解包 Python 源码并打补丁。这样能验证上游 SHA-256，且无需修改镜像的全局包。仓库内 `benchmark/sglang_src` 的依赖版本不同，不把它加入 PYTHONPATH。补丁脚本目录名带有 a100，但也包含 DeepEP normal 路径。

```bash
mkdir -p "$AERO_ROOT/runtime/wheels"
python3 -m pip download --no-deps --only-binary=:all: --index-url https://pypi.org/simple \
  --dest "$AERO_ROOT/runtime/wheels" sglang==0.5.6.post2
WHEEL="$AERO_ROOT/runtime/wheels/sglang-0.5.6.post2-py3-none-any.whl"
echo "cb542f7adeec56bbb5598443c52d0f347fab74dbb5df09d37cad69eaec780c54  $WHEEL" | sha256sum -c -
python3 -m zipfile -e "$WHEEL" "$PYTHONPATH"
python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import os
assert Path(find_spec("sglang").origin).resolve().parent == Path(os.environ["PYTHONPATH"]).resolve() / "sglang"
PY
mkdir -p "$PYTHONPATH/sglang/srt/managers/pb_oeplb"
cp OEPLB/src/*.py "$PYTHONPATH/sglang/srt/managers/pb_oeplb/"
python3 OEPLB/quickstart_a100/patch_sglang.py
python3 -m sglang.launch_server --help > "$AERO_ROOT/private/server-help.txt"
grep -- '--enable-aero' "$AERO_ROOT/private/server-help.txt"
python3 -m pip list --format=freeze > "$AERO_ROOT/private/packages.txt"
```

出现补丁锚点错误、版本错误或导入了镜像原来的源码时，先修复 Python 路径。若变更了 `OEPLB/src`，重新复制并通过下面的检查，重启全部实验组。不要在一个对照组中途更换代码。

## 4. 先做短验收，再下载主模型

```bash
python3 B300/preflight.py --strict --out "$AERO_ROOT/private/gpu.json"
timeout 600s python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
  OEPLB/tests/test_async_swap_cuda.py 2>&1 | tee "$AERO_ROOT/private/ipc.log"
```

1. 检查 `gpu.json` 的 `status`。严格测试核对活动源码、八张卡的计算能力、双向 P2P、Gloo/NCCL、DeepEP、实际对齐和 CUDA IPC 接口。它还在 GPU 0 上执行分成两组、权重正负相反的 FP8 grouped GEMM，核对输出。该探针只检测可用性，不能作性能数据。
2. 多进程测试实际传输权重和量化参数，验证提交前后取值及跨进程一致性。确认八个进程全部通过且没有跳过。八卡真实 DeepEP 分发还要由后续服务冒烟测试验证。
3. 若缺少 `deep_gemm`、`deep_ep`、`nvcc` 或出现不支持的架构，先查是否使用了正确的完整镜像和 CUDA 工具链。核对 `torch.__version__`、`torch.version.cuda`、`nvcc --version` 以及私有清单中的实际路径。不要通过关闭 JIT、改成原始 token、跳过迁移或混用新版 SGLang 来宣告通过。把脱敏错误及已验证的版本写到 [交接文件](COMMUNICATION.md)。

## 5. 固定模型版本，下载一次并验证

首次下载解析 [Qwen3-235B-A22B-FP8](https://huggingface.co/Qwen/Qwen3-235B-A22B-FP8) 的不可变提交。重试使用同一个提交和目录，避免不同组拉取不同版本。以下命令只访问公开模型，遵循 [Hugging Face 下载接口](https://huggingface.co/docs/huggingface_hub/guides/download)。

```bash
python3 - <<'PY'
import os, re
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
repo = "Qwen/Qwen3-235B-A22B-FP8"
pin = Path(os.environ["AERO_ROOT"]) / "private/model.sha"
if not pin.exists():
    rev = HfApi().model_info(repo).sha
    assert re.fullmatch("[a-f0-9]{40}", rev)
    pin.write_text(rev + "\n")
rev = pin.read_text().strip()
assert re.fullmatch("[a-f0-9]{40}", rev)
snapshot_download(repo_id=repo, revision=rev, local_dir=os.environ["MODEL"], max_workers=8)
PY
python3 B300/preflight.py --strict --model "$MODEL" --out "$AERO_ROOT/private/strict.json"
(cd "$MODEL" && sha256sum config.json tokenizer*.json model.safetensors.index.json *.safetensors) \
  > "$AERO_ROOT/private/model-files.sha256"
sha256sum "$AERO_ROOT/private/model-files.sha256"
```

后续运行脚本传入 `--preflight "$AERO_ROOT/private/strict.json"`。只有这份清单同时包含通过的 GPU 实测和模型检查。模型检查会验证配置与权重索引中的分片存在且非空。文件哈希是本地复现记录，后续组复用该目录，不必每次重读几百 GB。单独携带一份已下载模型时，须核对版本和已有文件哈希再复用。Git 仅记录模型仓库名、提交 SHA 和清单摘要。

## 6. 预编译和切入主实验

保持与正式服务相同的 EP 和冗余配置。下例复用 `engine.build` 生成的后端参数，使用 Identity 先做 EP8 的编译。计入墙钟预算，单独保存日志。不要并行启动两个占满相同 GPU 的服务。

```bash
python3 - <<'PY' > "$AERO_ROOT/private/compile-ep8.log" 2>&1
import os, subprocess
from B300.engine import build
cmd, extra = build(os.environ["MODEL"], "identity", 8, 30000)
cmd[2] = "sglang.compile_deep_gemm"
subprocess.run(cmd, env={**os.environ, **extra}, check=True, timeout=3600)
PY
```

确认有成功编译和正常退出的记录，再按 [实验说明](README.md) 运行服务冒烟。若首次 EPLB 增加冗余专家或调整为 EP4 后触发新形状编译，先在对应配置下完成预热，确认测量阶段不再编译。若预编译进程超时，先查自己的子进程和端口是否已退出。保留失败记录，不要终止其他作业。
