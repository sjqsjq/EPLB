# V4.1-Flash 与 GLM-5.3 的离线规划回放

**只回答一个问题。在同一组真实路由上，AERO 规划器提出的交换可以降低多少 GPU 峰值负载？** 本工具在 CPU 上执行一次规划，不运行服务、调度或迁移。它不能证明吞吐量、TTFT、TPOT 或迁移净收益，也不能验证新模型已经接入 AERO。

## 如何取得输入

在原版 SGLang 上单独采集一段实测 Prefill 路由，固定 EP8、单副本和布局，不开启动态 EPLB。日志采集会增加开销，不把该次运行加入端到端对照。原生服务成功返回文本或完成空跑均不能替代路由记录。工具不自动给新版 SGLang 打钩子。

1. 选取文本模型每个路由层真实选出的**逻辑专家 ID**。去掉共享专家、无效行、Decode 行、MTP 和辅助预测分支。遇到哈希路由层，须记录实际选中结果并在元数据中列出层号，规划器冻结这些层，计算整体负载时仍计入它们。无法核对哈希分支或实际 ID 时停下，在 [留言](COMMUNICATION.md) 记录缺失项。
2. 对每个真实前向、每层分别使用 `torch.bincount(ids.reshape(-1).long(), minlength=E)`。先核对有效 ID 范围和每个 token 的 top-k。各 DP 分片按同一个全局前向编号汇总，TP 重复观察到的同一批 token 只计一次。每层的计数和必须等于全组有效 Prefill token 数乘 top-k。不要把共享专家拼在向量末尾。
3. 从实际执行的 grouped GEMM 或 dispatch 路径记录沿输入行方向的对齐粒度。精确填充回放要求每个专家在该前向中只有一次参与统计的执行，同层各卡对齐粒度一致。独立分块多次执行、混合 Decode、卡间粒度不同或无法确认对齐时，仅可做原始计数分析。量化配置的 `weight_block_size` 不能用于此处。
4. 以 UTF-8 JSONL 保存到私有目录。按真实前向顺序写入，不混用会话和模型。没有逐前向实测数据时，跳过回放并说明原因，禁止根据吞吐量或整段累计计数反推。

## JSONL 约定

首行是一个 JSON 对象，所有字段均来自本次采集。

| 字段 | 要求 |
|---|---|
| `model_id` | `v41flash`、`glm53` 或旧版在线正确性受阻时的 `v3` |
| `capture_id`, `model_revision`, `runtime_revision` | 无敏感信息的采集编号、模型提交号和实际 SGLang 版本或提交号 |
| `source`, `ep`, `unreplicated`, `fixed_placement` | 分别为 `"native_prefill"`、`8`、`true`、`true` |
| `hash_layers` | 已核对的哈希层原始编号数组，确认不存在时填 `[]` |
| `physical_to_logical` | 已核对顺序布局时填 `"identity"`，否则每层给出按 GPU 编号、卡内槽位排列的逻辑专家 ID 数组，每层是 0 到 E−1 的排列 |
| `alignment_source` | 说明行粒度取自哪个实际算子和日志字段，仅原始计数分析可省略 |

之后每行一个 JSON 对象。包含严格递增的整数 `forward_id`、全组有效 Prefill 行数 `tokens`、各层各逻辑专家的非负整数矩阵 `counts`，以及实测行粒度 `block_rows`。粒度可以为正整数或按层排列的一维正整数数组。仅原始计数分析可省略粒度。

- [V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) 使用文本层 0–39，矩阵 40 × 384，top-6。每卡每层 48 个路由专家。
- [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) 跳过前三层，依次使用 3–77，矩阵 75 × 256，top-8。每卡每层 32 个路由专家。
- DeepSeek-V3 跳过前三层，依次使用 3–60，矩阵 58 × 256，top-8。若旧版在线验收失败，也可使用独立的原生 Identity 采集回放。

### 使用原生逐前向 recorder（固定 DP8/EP8）

在独立的采集源码副本上执行 `python3 B300/patch_route_recorder.py --sglang-package /path/to/copy/sglang`，为原生逐前向 recorder 补充实际 forward mode、有效 token 数和 extend token 数。确认实际运行 TP8/DP8/EP8、无重复专家、固定映射、共享专家不融合且无草稿模型，使用 `--expert-distribution-recorder-mode per_pass` 启动原生服务，调用 `/start_expert_distribution_record`，完成冻结请求流后调用 `/stop_expert_distribution_record` 和 `/dump_expert_distribution_record`。使用 `SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR` 将八份私有 `.pt` 保存至采集目录。

用 `python3 B300/convert_native_routes.py --model-id <id> --capture-id <session> --revision <模型提交> --runtime <实际版本> --output "$RUN/routes.jsonl" --hash-layers <实际编号> -- "$RUN"/recorder/*.pt` 转换。无哈希层时 `--hash-layers` 留空，保留后面的 `--`。转换器要求八个 rank 的真实 forward ID 对齐、逐 rank 的每层计数与有效行数及 top-k 完全一致，且映射排列一致；排除混合、Decode 和其他非纯 Prefill 前向。只有实际 DP8 唯一输入分片、固定单副本成立时执行此路径。此转换不声称知道 GEMM 行对齐，回放必须加 `--token-proxy`。

## 运行与解读

使用装有 NumPy 和 PyTorch 的 Python，CPU 版即可。在仓库根目录运行。预先固定用于规划的前向数量，后续前向只用于检验该布局。以下命令要求超过 16 个有效前向，目录变量须为本次模型的私有采集目录和独立归档目录。

```bash
python3 -B -m unittest discover -s B300 -p test_replay_routes.py
python3 B300/replay_routes.py --input "$RUN/routes.jsonl" \
  --fit-forwards 16 --budget 300 --output "$OUT/replay.json"
```

- 不指定 `--fit-forwards` 时，所有前向都用于规划，只能报告样本内结果。对齐信息不足时加 `--token-proxy`，另存 `replay_tokens.json`。此时一行按一个原始 token 计，不能称为填充负载实验。
- 工具逐次对齐后再求和，各层按实测粒度的最大公约数确定最小变化单位。比较固定原布局与模拟布局的最差层 GPU 最大值/均值、各层 GPU 峰值之和及其相对降幅。后续窗口沿用规划结果，不再搜索，负收益和零交换原样保留。
- `planned_swaps` 只是计划交换数。原始数据保留在私有盘。只归档带 `scope=offline_planner_only` 的结果 JSON 和采集说明，勿送入服务实验的 `export.py`。脚本拒绝覆盖已有结果。

### SGLang 1.0.1 采集

在独立新版环境中复制当前安装的 sglang 包到 `$AERO_ROOT/runtime/modern-capture/sglang`，按前述方式仅给此副本打 recorder 补丁。使用 `python3 B300/capture_modern.py --model-id "$id" --session "$SESSION" --root "$AERO_ROOT" --until "$END_UTC"`，每次使用新的采集编号。该命令只采集，不导出服务性能。使用 2048 条连续换域请求，1024/1，并发 128，命令行分块上限传入 16384，经新版 SGLang 按 attention DP8 切分后各组为 2048。新版的 `--attn-dp-size 8` 在 TP8 内分组。记录时强制检查 TP8、注意力 DP8、注意力 TP1、CP1、MoE EP8，只有在这些条件下才使用 `global_num_token_non_padded_cpu` 作为本地有效行数。随后按上文逐层核对每个 rank 的实际计数，单独检查转换所得 token 总数与请求相符。不要将采集会话算作有效的原生性能对照。
