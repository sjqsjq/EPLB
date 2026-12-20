# B300 远端安装与验收

本页只适用于 Qwen3-235B-A22B-FP8（`q235`）和 DeepSeek-V3（`v3`）的 AERO 对照实验。两者共用 SGLang 0.5.6.post2，分别固定权重、验收和运行。其余两款模型 `v41flash` 和 `glm53` 使用独立的原版 SGLang 环境，按 [NEW_MODELS.md](NEW_MODELS.md) 执行。切换环境时请关闭本页的服务并开新终端，不要把下方补丁路径带到原版环境。

所有命令在容器里的仓库根目录用 Bash 执行。设备分配开始即计时，48 小时含安装与归档。这里给出的镜像、补丁和自检需要在目标节点验收，本地解包测试不代表八卡已经跑通。

## 1. 让平台启动一个八卡环境

镜像是装好用户态依赖的文件系统。平台可以代拉镜像、分配 GPU、挂载 SSD，再交付一个终端。自管 Docker 则由机器管理员在宿主机配置 Docker Engine、NVIDIA Container Toolkit、GPU 可见性和挂载。两条路径能用同一份镜像。模型权重需单独下载，GPU 驱动由宿主机提供。

本轮优先使用平台交付的容器，不需要在里面装 Docker。若平台只能提供裸机，先让管理员按 [NVIDIA 的容器运行时指南](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) 配好系统。实验 agent 无需改驱动、重启服务或使用特权容器。

- [官方镜像清单](https://hub.docker.com/layers/lmsysorg/sglang/v0.5.6.post2/images/sha256-8c5dd4028551e5bf228551d1656cada22d9686408c7cdbbe1948aecd95a99010) 为 `lmsysorg/sglang:v0.5.6.post2`，架构 linux/amd64。按清单摘要拉取可固定同一构建。
- 镜像引用为 `lmsysorg/sglang@sha256:8c5dd4028551e5bf228551d1656cada22d9686408c7cdbbe1948aecd95a99010`。平台只接受标签时，记录实际解析的摘要。如有差异，先核对构建和依赖。
- [该版本的 Dockerfile](https://github.com/sgl-project/sglang/blob/v0.5.6.post2/docker/Dockerfile) 默认使用 CUDA 12.9.1，包含针对 SM 10.3 的 DeepEP 编译配置。宿主机 `nvidia-smi` 的 CUDA 字段不能代替镜像内 `nvcc` 和 PyTorch 的实测版本。
- 单容器可见八卡，保留 P2P、共享内存（建议 64 GiB）、本机多进程通信和持久 SSD，供八个进程使用。不需要公开推理端口。按第 5 步的模型清单核对剩余空间和平台配额，确认重启后文件仍可用。镜像层也不能挤爆系统盘。

## 2. 建立工作目录并采集私有环境信息

如果容器挂载路径不同，仅替换下面第一行。例如对接人提供的是可写持久目录 `/home/admin`，可用 `/home/admin/aero-b300`。仓库也放在持久卷上，但工作目录不要放入仓库。

```bash
export AERO_ROOT="/ssd/1/$(id -un)/aero-b300"
set -eu -o pipefail
umask 077
mkdir -p "$AERO_ROOT"/{private,runtime,models,cache,tmp}
df -h "$AERO_ROOT" /dev/shm
cat > "$AERO_ROOT/env.sh" <<'ENV'
export B300_STAGING_MIB=4096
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

镜像提供 torch、sgl-kernel、DeepEP 等依赖。使用 [PyPI 的 0.5.6.post2 wheel](https://pypi.org/pypi/sglang/0.5.6.post2/json) 单独解包 Python 源码并打补丁。这样能验证上游 SHA-256，且无需修改镜像的全局包。直接使用本分支的补丁脚本和 AERO 模块。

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
python3 B300/patch_sglang.py
python3 -m sglang.launch_server --help > "$AERO_ROOT/private/server-help.txt"
grep -- '--enable-aero' "$AERO_ROOT/private/server-help.txt"
python3 -m pip list --format=freeze > "$AERO_ROOT/private/packages.txt"
```

出现补丁锚点错误、版本错误或导入了镜像原来的源码时，先修复 Python 路径。若变更了 `OEPLB/src`，重新复制并通过下面的检查，重启全部实验组。不要在一个对照组中途更换代码。

在 B300 上还需要核对 Triton 实际选择的 assembler。如果 Triton 随附的 CUDA 12.8 `ptxas` 报 `Value 'sm_103a' is not defined for option 'gpu-name'`，而镜像内 CUDA 12.9 的 `ptxas --help` 列出了 `sm_103a`，可在旧版环境的 `env.sh` 中统一加入 `export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas`。确认 `python3 -c 'from triton import knobs; print(knobs.nvidia.ptxas.version)'` 为 `12.9`，实际编译并执行一个 Triton CUDA 核验算结果，再重新预编译。所有对照方法必须使用同一 assembler；在 provenance 中记录版本与失败尝试。

如果 sgl-kernel 0.3.19 的 RMSNorm 报 `no kernel image is available for execution on the device`，先用 `cuobjdump -lelf` 检查实际加载的 `sm100/common_ops.abi3.so` 是否包含 SM103a。现场容器及同版本 PyPI wheel 均缺失该架构。对具备 CUDA 12.9 和固定版上游源码的容器，可执行 `bash B300/rebuild_sgl_kernel_sm103.sh`（默认 `SGLANG_SOURCE=/sgl-workspace/sglang`）。脚本固定上游 0.5.6.post2 源码提交，仅重新编译 SM103a precise-math `common_ops`，安装至旧版 Python overlay。记录私有构建日志和二进制 SHA-256，再执行严格预检；必须对所有比较方法使用同一构建。

## 4. 先做短验收，再下载主模型

```bash
python3 B300/preflight.py --strict --out "$AERO_ROOT/private/gpu.json"
timeout 600s python3 -m torch.distributed.run --standalone --nproc-per-node=8 \
  OEPLB/tests/test_async_swap_cuda.py 2>&1 | tee "$AERO_ROOT/private/ipc.log"
```

1. 检查 `gpu.json` 的 `status`。严格测试核对活动源码、八张卡的计算能力、双向 P2P、Gloo/NCCL、DeepEP、实际对齐和 CUDA IPC 接口。它还在 GPU 0 上执行分成两组、权重正负相反的 FP8 grouped GEMM，以及原生 sgl-kernel RMSNorm，核对输出。探针只检测可用性，不能作性能数据。
2. 多进程测试实际传输权重和量化参数，验证提交前后取值及跨进程一致性。确认八个进程全部通过且没有跳过。八卡真实 DeepEP 分发还要由后续服务冒烟测试验证。
3. 若缺少 `deep_gemm`、`deep_ep`、`nvcc` 或出现不支持的架构，先查是否使用了正确的完整镜像和 CUDA 工具链。核对 `torch.__version__`、`torch.version.cuda`、`nvcc --version` 以及私有清单中的实际路径。不要通过关闭 JIT、改成原始 token、跳过迁移或混用新版 SGLang 来宣告通过。把脱敏错误及已验证的版本写到 [交接文件](COMMUNICATION.md)。

## 5. 按模型固定版本、检查容量和下载

先读取两款模型的文件清单及配置。此步不下载权重分片。使用 [Qwen3-235B-A22B-FP8](https://huggingface.co/Qwen/Qwen3-235B-A22B-FP8) 和 [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) 各自的官方仓库。每个模型的完整提交 SHA 和文件大小保存在 `$AERO_ROOT/private/<id>.pin.json`，配置检查结果见 `<id>.metadata.json`。

```bash
python3 B300/models.py list
for id in q235 v3; do
  python3 B300/models.py inspect --model-id "$id" --root "$AERO_ROOT"
done
df -h "$AERO_ROOT"
```

根据清单核对模型盘的剩余容量。下载器默认在目标文件系统额外保留 64 GiB。若配额不足，先联系平台扩容或安排另一持久卷。请勿删除其他任务的权重，也不要把两个版本混装到同一目录。

以下命令一次只准备一个模型。先用 `q235`，轮到 `v3` 时把第一行改为 `export id=v3`，重跑本段和第 6 步。中断后重试同一命令，下载器会沿用原提交。重新登录后也要设好当前的 `id` 和 `MODEL`。

```bash
export id=q235
export MODEL="$AERO_ROOT/models/$id"
python3 B300/models.py fetch --model-id "$id" --root "$AERO_ROOT" --reserve-gib 64 --workers 8
python3 B300/preflight.py --strict --model-id "$id" --model "$MODEL" \
  --out "$AERO_ROOT/private/$id.strict.json"
```

必须看到 `passed`。后续运行只传当前模型的 `--preflight "$AERO_ROOT/private/$id.strict.json"`。预检会核对权重索引、分片清单、配置、tokenizer 及选定模型的 FP8 grouped GEMM 形状。分片的大小与修改时间不能证明内容完全一致。若需要逐文件核验，可在非计时阶段生成本地哈希清单，每个固定版本只做一次。

```bash
(cd "$MODEL" && sha256sum config.json tokenizer*.json model.safetensors.index.json *.safetensors) \
  > "$AERO_ROOT/private/$id.model-files.sha256"
sha256sum "$AERO_ROOT/private/$id.model-files.sha256"
```

## 6. 预编译和切入主实验

八卡服务统一使用 `--tp-size 8 --ep-size 8 --dp-size 8 --pp-size 1`，启用 DP attention，使用 DeepEP normal 和 FP8 DeepGEMM，关闭 CUDA Graph。V3 各对照组还须有 `--disable-shared-experts-fusion`。前 3 层为稠密层，后 58 层只迁移路由专家。按 [V3 验收说明](DEEPSEEK.md) 核对共享专家隔离、权重和量化尺度。

下例复用正式服务的启动参数，先编译 EP8 的 Identity 配置。整个过程计入墙钟预算，日志按模型隔离。不要在同一组 GPU 上并发运行编译和推理。

```bash
python3 - <<'PY' > "$AERO_ROOT/private/$id.compile-ep8.log" 2>&1
import os, subprocess
from B300.engine import build
alias = os.environ["id"]
assert alias in ("q235", "v3")
cmd, extra = build(os.environ["MODEL"], "identity", 8, 30000, model_id=alias)
if alias == "v3":
    assert "--disable-shared-experts-fusion" in cmd
cmd[2] = "sglang.compile_deep_gemm"
subprocess.run(cmd, env={**os.environ, **extra}, check=True, timeout=3600)
PY
```

确认预编译正常退出，再按 [服务器操作说明](../AGENTS.md) 为当前模型单独运行服务验收。AERO 使用 CUDA IPC 进行单机跨卡迁移。每卡暂存预算设为 4096 MiB，检查 `launch.json` 与 `audit.json` 中的实际设置、暂存跳过次数和提交次数。检查请求是否成功、串行输出是否一致，以及计时阶段有无临时编译。预检和 IPC 测试通过仍不能证明服务中的迁移已经生效。

若 EPLB 增加冗余专家或切换到其他 EP 配置后触发新形状编译，先在对应配置下预热。若预编译超时，先查自己的子进程和端口是否已退出。保留失败记录，不要终止其他作业。
