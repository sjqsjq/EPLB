# 新模型的原版服务验收与 AERO 移植

`v41flash` 对应 DeepSeek-V4.1-Flash，`glm53` 对应 GLM-5.3。先测原版 SGLang，确认模型能够推理，再尝试 EP8 和在线迁移。两者都不走 0.5.6.post2 的补丁、预检或 `export.py`。原版服务结果只证明服务可用和基准性能。

## 独立环境

[SGLang 的 DeepSeek-V4.1 指南](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx) 提醒部分正式版本缺少支持。B300 可从官方预览镜像开始。[GLM-5.3 模型卡](https://huggingface.co/zai-org/GLM-5.3) 也提供 SGLang 部署入口。先按官方说明确认当前预览构建包含目标模型的注册与量化支持，再让平台按对应的 linux/amd64 摘要启动独立容器。下面的命令用于解析 [官方镜像清单](https://registry.hub.docker.com/v2/repositories/lmsysorg/sglang/tags/latest)，可通过 `SGLANG_TAG` 指定官方推荐的更新构建。

```bash
python3 - <<'PY'
import json, os, re, urllib.request
tag = os.environ.get("SGLANG_TAG", "latest")
assert re.fullmatch("[a-zA-Z0-9_.-]+", tag)
url = "https://registry.hub.docker.com/v2/repositories/lmsysorg/sglang/tags/" + tag
with urllib.request.urlopen(url, timeout=30) as r:
    images = json.load(r)["images"]
image, = [i for i in images if i["os"] == "linux" and i["architecture"] == "amd64"]
assert re.fullmatch("sha256:[a-f0-9]{64}", image["digest"])
print(image.get("last_pushed"))
print("lmsysorg/sglang@" + image["digest"])
PY
```

本地查到的 `latest` 曾指向 2026-12-01 构建，可能早于模型更新。如果现场解析结果仍较旧或缺少目标架构，按上述官方指南查找更新的预览构建并重新解析。安装后用本地 `config.json` 中的 `architectures` 核对镜像中的模型注册表和算子支持。后续复测固定实际通过验收的完整镜像摘要，换构建时另开会话。

新容器挂载相同持久卷和 B300 分支，保留八卡互联和至少 32 GiB 共享内存。不要加载旧环境的 `env.sh`。在仓库根目录设置同一 `AERO_ROOT` 和原分配的含时区截止时间 `END_UTC`。运行以下检查，确认导入路径不指向旧版补丁。每次只跑一个服务。

```bash
set -eu -o pipefail
umask 077
: "${AERO_ROOT:?需要持久目录}" "${END_UTC:?需要原分配的截止时间}"
mkdir -p "$AERO_ROOT/private" "$AERO_ROOT/cache/modern"
export HF_HOME="$AERO_ROOT/cache/modern/hf"
export TRITON_CACHE_DIR="$AERO_ROOT/cache/modern/triton"
python3 -c 'import torch,sglang; print(sglang.__file__,sglang.__version__,torch.__version__,torch.version.cuda); assert torch.cuda.device_count()==8'
python3 -m sglang.launch_server --help > "$AERO_ROOT/private/modern-help.txt"
python3 B300/modern.py run --help
```

## 逐个模型运行

先跑下列命令。切换模型时改为 `export id=glm53 SESSION=glm53-01` 并重跑这一段的其余命令。下载前比较 `download_bytes`、`free_bytes` 和实际配额，留出缓存和日志空间。中断后沿用该模型的私有 pin。

```bash
export id=v41flash SESSION=v41flash-01
python3 B300/modern.py plan --model-id "$id" --root "$AERO_ROOT"
python3 B300/models.py inspect --model-id "$id" --root "$AERO_ROOT"
python3 B300/models.py fetch --model-id "$id" --root "$AERO_ROOT"
python3 B300/modern.py run --model-id "$id" --root "$AERO_ROOT" \
  --until "$END_UTC" --session "$SESSION"
```

默认 TP8。在同一服务上先执行 4 个串行探针和 128 条 1024/1 请求验收（并发 8），再自动运行 Prover 和换域负载，各 4096 条，输入 1024、输出 32、并发 128。使用模型自带模板，保留原模型的精度配置。验收失败时不要用未完成的数据作对照。若还有时间和兼容的专家并行后端，单独验证 EP8。

```bash
export SESSION="$id-ep8-01"
python3 B300/modern.py run --model-id "$id" --root "$AERO_ROOT" \
  --until "$END_UTC" --session "$SESSION" --ep8
```

另开终端设置相同的 `AERO_ROOT` 和 `SESSION` 后监控进度。每个用例的客户端日志位于 `probe/`、`prover/` 或 `switch/` 下的 `client.log`。

```bash
RUN="$AERO_ROOT/private/$SESSION"
cat "$RUN/status.json"
tail -n 30 -F "$RUN/progress.jsonl" "$RUN/server.log"
```

剩余时间不足 90 分钟时不再启动下一组。若需主动暂停，执行 `touch "$RUN/STOP"`，脚本将在下一次检查时停止。重试使用新会话名和原分配截止时间。每完成一组就自动更新 `B300/results/$SESSION/summary.csv`。在同目录的 `provenance.md` 记录镜像摘要、模型和代码提交、实际并行方式、算子、失败与跳过原因。按 [AGENTS.md](../AGENTS.md) 同步脱敏汇总和[留言](COMMUNICATION.md)，不要上传权重或逐请求日志。

## 在线移植与短时排错

1. 先看第一个报错。模型类型不识别时核对权重配置与镜像里的模型注册表。算子不支持时核对设备架构、量化布局与后端。显存不足先检查自有残留服务、KV 缓存和上下文上限。每次只改变一个条件并另开会话。每个阻塞先限时排查 15 分钟，留下首个错误和下次尝试建议后继续其他模型。
2. EP8 启动后先核实路由专家确实跨卡分布。另建独立源码副本，保留原版服务作对照。沿当前版本的 router、dispatch 和权重加载路径定位真实层号、专家 ID、有效 Prefill token 与实际分块。先接只读统计，剔除共享专家和稠密层，对照同一批输入检查路由总数。可按 [REPLAY.md](REPLAY.md) 先验证规划器。
3. 对照原版布局试一次可回退的专家交换。核对权重、量化尺度、打包格式和全部相关映射，尤其检查 Flash 的混合精度路径。迁移完成前保持旧布局，在前向边界统一切换。验证串行探针、实际提交及下一次前向的路由归属，再做同配置端到端对照。TP8 原版、EP8 原版、离线回放及在线 AERO 各自汇报。仅将同模型、同版本、同后端、同并行配置和同请求流的实测配对用于计算在线增益。

### 独立 SGLang 1.0.1 环境实测排错

现场 PyTorch 2.15.0+cu132 使用独立虚拟环境中 CUDA 13.2.86 的编译器和运行库。SGLang 提示其测试组合为 CUDA 13.4，须保留这一差异。1.0 的关闭图参数分为 `--disable-prefill-cuda-graph` 与 `--disable-decode-cuda-graph`。本次 FlashInfer 0.7.7 在 V4.1 后处理时编译 fp4_quantization_103 需要 cuRAND 头文件，生成的 Ninja 文件使用 CUDA_HOME/lib64 和 -lcudart。在当前独立 Linux venv 的 pip CUDA 13 布局中可按下列方式补齐。不要在系统 CUDA 目录操作。

```bash
export CUDA_HOME="${VIRTUAL_ENV:?需要独立新版虚拟环境}/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
uv pip install --python "$VIRTUAL_ENV/bin/python" nvidia-curand==10.4.5.76
test -f "$CUDA_HOME/include/curand_kernel.h" && test -f "$CUDA_HOME/lib/libcudart.so.13"
test -e "$CUDA_HOME/lib64" || ln -s lib "$CUDA_HOME/lib64"
test -e "$CUDA_HOME/lib/libcudart.so" || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
FLASHINFER_WORKSPACE_BASE="$HOME/.cache/sglang" python - <<'PY'
import torch
from flashinfer.quantization.fp4_quantization import block_scale_interleave
for rank in range(8):
    with torch.cuda.device(rank):
        x = (torch.arange(4096, device="cuda") % 251).to(torch.uint8).view(128, 32)
        y = block_scale_interleave(x)
        torch.cuda.synchronize()
        assert y.shape == (4096,) and y.dtype == torch.uint8
        assert torch.equal(x.flatten().sort().values, y.sort().values)
PY
```

该探针只核对可执行性、形状、类型和值集合，不保证排列语义或完整服务正确性。

### SGLang 1.0.1 实验性 AERO 验收入口

仅在独立新版环境使用，原生 TP8 和只读采集副本都不加载此补丁。先完成真实路由检查，确认 DeepEP normal、TP8、attention DP8、EP8、无冗余、无共享专家融合。V4.1 还要设置 `SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=0`，它的独立尾层图不受通用图开关控制。新版入口已加入该设置，并等待服务预热完成的日志后再提交请求。

```bash
python3 B300/patch_modern_aero.py --root "$AERO_ROOT"
export SESSION="${id}-modern-pilot-01"
for arm in identity repeat diagnostic aero; do
  python3 B300/modern_pilot.py --root "$AERO_ROOT" --model-id "$id" \
    --session "$SESSION" --until "$END_UTC" --arm "$arm" || break
done
```

同一组内使用一份冻结输入和同一份源码。验收限定 2048 条连续换域、1024/1、并发 128、每组重新加载、4 个前后串行探针。仅诊断组把搜索限制为 1 对，验证实际 IPC 字节、发布映射、下一次命中移动专家的真实前向，再执行逆交换并检查恢复。诊断不参与计时比较。常规 AERO 仍采用 300 预算、最小 8 对、4096 MiB 暂存。逐层权重与尺度别名、共享隔离、路由层号、采样行数、每层一次分发和算子对齐必须通过。未支持的打包、额外缓冲或后端直接停止。检查客户端并发匹配率、重复基线和服务日志，未完成探针或无法证明迁移时不得声称有效在线增益。此入口仅用于验收。

V4.1-Flash 的 EP8 文本组统一使用 SGLang 1.0.1 的 `--language-model-only`，包括路由采集、重复基线、诊断和在线 AERO。该模型的视觉模块在 CUDA 上只接受 MegaMoE 的跨卡交换，使用 DeepEP normal 加载视觉模块会在启动时失败。固定负载均使用文本输入，不对视觉服务作结论。TP8 原生记录和 GLM 参数保持原样。

### 布局交叉验证

两个新版模型的短验收均出现完整 AERO 的并发输出差异高于重复 Identity 的现象。使用 B300/modern_layout.py 进行非计时诊断。它在全新私有副本运行原来的完整策略，开启 IPC 字节审计。它使用已验收的 2048 条换域流，按发送序号每 32 条取一条，四段各 16 条，不根据结果筛选。固定 DP0、单请求、1024/1。每次探针开始时同步待提交计划，暂停新采样和迁移，逐 rank 验证布局固定和有效行数。依次测原布局、重复原布局、真实换域负载后的在线布局、直接加载同一最终映射。只上传每段差异数、核验范围和异常信息，保留全部结果。这里的对照不能替代原有串行验收或单独计时。

```bash
python3 B300/modern_layout.py --root "$AERO_ROOT" --until "$END_UTC" \
  --model-id "$id" --session "$SESSION" --pilot "$PILOT"
```

PILOT 使用已通过四组验收且含相邻未动槽核验的同一模型会话。SESSION 必须是全新的模型前缀会话。若相同布局下在线和直接重载有输出差异，继续排查权重、映射或执行路径，不能据此宣称迁移正确。

### 新版 EP8 配对

使用独立的 modern_pairs.py，不运行旧版 export.py。先检查四组 modern_pilot.py 的全部证据和源文件摘要，再按上节核对布局。不将独立核验的错误归为噪声。如发现同一布局下在线搬运与直接加载不一致，暂停该模型的正式结论，保留问题和原始数据。

```bash
python3 B300/modern_pairs.py --root "$AERO_ROOT" --until "$END_UTC" \
  --model-id "$id" --session "$id-pairs-01" --pilot "$PILOT" \
  --scenario prover --block 1
```

每次只跑一个模型的一个场景、一个块。场景可选 prover、book、switch，块号 1–3。使用固定 8192 条 1024/1 请求、并发 128。Identity、重复 Identity 和完整 AERO 各自加载一次服务，场景与块号决定轮换顺序。探针前后各 4 条，不计入请求时间。串行和跨组输出必须匹配，确认有效请求与零缓存命中、八个 rank 的计划下发及提交序列一致。policy_noop 必须单列。完整 AERO 关闭额外字节审计，不改变真实迁移。对照中应保留重复基线自身的并发差异，不能仅凭串行一致性宣称输出等价。

summary.csv 使用与本块 Identity 对比的吞吐变化和 P95 变化，P95 正值表示延迟增加。只输出三组都验证过的配对。正式复测使用原会话并传入相同 PILOT。失败会话和无效组在私有目录保留，另记入 provenance.md 和双方留言。

完整策略诊断把路由核对与单对回滚分开。仅在专用非计时副本中记录有效采样行。先复制逻辑路由器的选择，再复制映射后的物理槽，在 DeepEP normal 的 buffer.dispatch 入口检查真实 topk_idx 与物理槽相等，且用当前物理到逻辑映射反查后逐项等于原选择。排除填充行。按已提交的累计对数区分布局，记录有效采样前向数、行数、路由项数及落在该次变动槽上的路由项次数。后者包含重复命中。未覆盖提交单列，不能把没有观察的提交解释为通过了命中检查。首个不符所在层记录在私有日志并停止。三处检查只验证真实分发入口，不代表所有下游算子或最终输出相同。

### 固定布局的首层归约复核

若原布局复测稳定、在线与直接加载相同而跨布局的 64 条串行输出有差异，使用已归档布局的私有目录，选发送顺序中第一条发生变化的输入。在独立副本按原始布局两次、直接加载最终布局一次，复现输入、布局和输出摘要。只截取第一个物理映射变化的 MoE 层。以该层输入、逻辑路由、门控和逐条专家结果是否一致为前提，复算 BF16 部分和及跨卡合并。另算 FP32 部分和作为单层反事实，不能由此推断整网输出或服务性能。此步骤不产生在线提交数据。

```bash
python3 B300/modern_combine.py --root "$AERO_ROOT" --until "$END_UTC" \
  --model-id "$id" --session "$id-combine-01" --layout "$id-layout-01"
```

## 追加机时：独立 source-ordered combine 诊断

可在独立 SGLang 1.0.1 AERO overlay 副本应用 `patch_canonical_moe_reduce.py <copied-sglang-package> --full-modern-byte-audit`。预留原版 overlay。该控制逐 top-k 位置通过真实 normal DeepEP combine 返回未加权专家 BF16 值，在源 rank 以原路由门控及固定顺序累加 FP32 后写回 BF16，从而避免按 EP rank 部分和舍入差异。默认关闭。model-specific legacy/modern 运行环境仍独立；先用相同 pinned runtime 的八 rank CUDA synthetic test，再执行 `modern_dual_canonical.py --model-id <v41flash/glm53> --mode native` 和独立 `--mode audit --overlay <copied-overlay>`，使用各模型各自新冻结双段2048×1024/1、C128、完全排空，不使用旧四段。全策略字节审计在独立副本中保持开启且禁用单对回滚。只有逐rank实际提交、字节、映射、同版重复/并发及原生串行一致性全部通过，才尝试 `--mode timed`。否则原始 native 与真实路由回放继续保留，新增失败单列。该数值归约变体不同于原生后端，不能用其诊断时间直接声称原生加速。
