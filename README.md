请基于当前 new-A800 分支的 AERO 实现，设计并完成一组新的
近均衡边际收益及专家迁移盈亏平衡实验。

本次实验用于论文的 Observation 2 和第 4.4 节
Skew-Aware Expert Migration Planning。

实验需要回答三个问题。

1. GPU 负载逐渐接近均衡时，进一步调整专家布局所带来的
   实际执行时间收益是否逐渐减小？

2. 当某一层的剩余峰值负载改善空间只有一个 padding block
   时，继续搜索和迁移是否仍然值得？

3. 在考虑实际规划、权重迁移及其与推理重叠的情况下，
   继续调整需要多少后续 forward 才能获得净收益？

请先阅读代码并核实当前环境，随后直接实现实验脚本、
运行实验、保存原始数据、分析并绘图。

不要预设实验结论，不允许手工修改任何实测值。
保留所有负收益及无有效交换的情况。

========================================
一、阅读现有实现
========================================

重点阅读以下文件。

OEPLB/src/paper_planner.py
OEPLB/src/paper_scheduler.py
OEPLB/src/async_swapper.py

OEPLB/vllm_a800/policy.py
OEPLB/vllm_a800/runtime.py
OEPLB/vllm_a800/worker.py
OEPLB/vllm_a800/run.py
OEPLB/vllm_a800/client.py
OEPLB/vllm_a800/review.py

同时定位之前已经完成的 A800 Grouped GEMM 微基准，
复用其中已经验证过的 Triton MoE 算子调用及计时代码。

所有新增实验放入独立目录。

OEPLB/vllm_a800/experiments/marginal/

不要直接修改 site-packages。
不要覆盖已经完成的实验。
保持原有 AERO 默认行为和已有实验命令不变。

记录 git commit、GPU 型号、驱动、CUDA、PyTorch、
vLLM、模型路径、模型精度及启动参数。

========================================
二、实验环境
========================================

使用当前已经验证成功的单机八卡 A800 环境。

Model: Qwen3-30B-A3B
GPU: 8 x A800
Precision: BF16
TP=8
EP=8
DP=1
PP=1
128 routed experts
16 experts per GPU
Top-k=8

使用当前实际运行的 vLLM V1 和 Triton MoE backend。
保持 eager execution，关闭 prefix caching、
async scheduling、speculative decoding 和 CUDA Graph。

确认实际模型层数、实际 BLOCK_SIZE_M、
专家矩阵维度以及 EP 映射。

初始服务配置沿用最新版已经成功运行的实验。

Concurrency=128
Input tokens=1024
Output tokens=1
Max batched tokens=4096
Requests=8192

数据集优先使用最新版 Prover 和 BookCorpus-medium。

额外增加一个 Prover→BookCorpus→Prover→BookCorpus
的切换负载，每个阶段 2048 个请求。

若发现现有输入是由文本循环补齐得到，
记录 original、crop、cycle 的数量。
另外尽可能获取原生长度足够的真实输入作验证。

========================================
三、第一阶段：采集真实路由与实际计算数据
========================================

在 Identity 固定布局下运行真实请求。
该阶段独立采集数据，不计入正式服务性能实验。

记录每个 forward、每层、每个逻辑专家收到的真实 token 数。

同时记录：

forward_id
window_id
layer_id
logical_expert_id
physical_expert_id
gpu_id
raw_token_count
actual_block_size_m
padded_rows
batch_token_count
request_ids
current_expert_map

每个专家、每次 forward 独立进行 padding 后再累加。

padded_rows = ((raw_tokens + b - 1) // b) * b

禁止先累加多个 forward 的 token 再统一 padding。

对每层验证：

sum(raw_expert_tokens) == valid_tokens * top_k

注意 TP8 模式下多个 worker 可能观察到相同的路由，
每个专家的工作量只能统计一次。

每 16 次 forward 构成一个主要分析窗口。
在诊断阶段对每次有效 Prefill 都完整采集。
正常在线服务对比时恢复 AERO 的真实采样策略。

优先保留 BLOCK_SIZE_M 固定为 128 的窗口。
出现不同分块大小的窗口单独保存及分析。

不要把多个分块大小的最大公约数直接解释为
真实算子的固定计算粒度。

对代表性层额外保存重放所需的数据：

hidden_states
topk_ids
topk_weights
layer_id
expert_map
actual kernel configuration

优先选择 0-based 层 4、12、19、36、45。
实际模型层数不符时调整并记录原因。

分批存储，避免一次性保存所有层的大型激活张量。
同一个模型的固定专家权重可以通过模型加载复用。

========================================
四、第二阶段：生成不同程度的均衡布局
========================================

复用现有 AERO 的真实规划器。

定义停止参数 tau。

R = floor((peak_load - lower_bound) / block_size)

当 R <= tau 时，不再继续处理该层。

实现以下三个版本。

tau=0  Aggressive
tau=1  Current AERO
tau=2  Conservative

算力允许时额外增加 tau=4。

仅修改候选层的停止条件。

当前版本在 compute_headroom 中使用 remaining > 1，
需要改为可配置的 remaining > tau。

build_swap_plan 在接受交换后重新将层加入候选队列时，
也需要同步采用相同的 tau。

policy.py 中 plan_window 的候选层预筛选同样需要统一。

参考代码：

def eligible_layer(peak, lower_bound, block_size, tau):
    remaining = math.floor(
        (peak - lower_bound) / block_size
    )
    return remaining > tau

实际实现优先沿用已有的整数运算，
避免浮点误差。

保留原有以下机制：

1. GPU 负载差引导候选生成。
2. 全层峰值验收。
3. 每次接受的交换必须降低至少一个计算块。
4. 最大搜索预算 300。
5. 不改变每张 GPU 的专家容量。
6. 不增加冗余专家。

每次接受交换后记录：

window_id
layer_id
swap_index
expert_a
expert_b
source_gpu
destination_gpu
peak_before
peak_after
ratio_before
ratio_after
headroom_before
headroom_after
remaining_blocks_before
remaining_blocks_after
candidate_checks
search_time
placement_hash

还需要逐项记录退出原因：

达到停止阈值
没有合法候选交换
多个 GPU 并列峰值
搜索预算耗尽
迁移对数不足
暂存空间不足
其他原因

先在 CPU 上使用所有采集窗口分析不同 tau
能够产生多少不同的专家布局。

特别统计有多少窗口能够真正形成 tau=1 与 tau=0
之间的差异。

如果两个版本最终布局完全相同，应当报告无差异，
不得通过放宽交换验收规则制造实验差异。

不要假设不同 tau 得到的全模型交换计划一定具有
相同的前缀，必须根据实际布局进行比较。

========================================
五、实验 A：固定布局的执行收益
========================================

目的为剥离规划和迁移成本，
测量进一步均衡能够产生多少实际执行时间收益。

对真实 captured input 重放同一层的以下布局：

初始布局
每次接受交换后的中间布局
当前 AERO 停止时的布局
Aggressive 最终布局

采用 tau=0 的完整单层交换轨迹研究边际收益。

对于每个布局，在计时前安装好对应的专家权重与映射。

所有布局保持以下内容完全一致：

输入 hidden states
每个 token 选择的 logical expert IDs
top-k routing weights
每个逻辑专家对应的权重
精度及底层算子配置

先进行正确性检查，再开始计时。

至少分别测量：

1. Grouped GEMM kernel time。
2. 包含必要分发、专家执行和结果合并的 MoE layer time。

如果当前后端无法可靠拆分某个部分，
报告实际能够测量的范围，不能混淆二者。

每个布局至少预热 5 次，正式重复 20 次。
边界附近的重要布局可增加至 50 次。

使用 CUDA events 计时。
对齐多 GPU 的同一次重复。
先得到同一次重复中最慢 GPU 的时间，
再统计这些重复的中位数。

不要对不同 GPU 的重复时间分别取中位数后
再随意拼接成一个执行时间。

轮换布局的测量顺序，避免温度及顺序偏差。
不得在被测 kernel 内进行磁盘 IO、模型加载、
专家迁移、额外 CPU 同步或数据类型转换。

对于连续两个布局：

saving_us = latency_before_us - latency_after_us

saving_us 为正代表继续均衡之后执行更快，
为负代表继续均衡之后执行变慢。

按照交换之前的剩余计算块上界分组：

R = 1
R = 2
R = 3-4
R = 5-8
R >= 9

另外按照调整后的 GPU-level imbalance ratio 分组：

1.60-1.80
1.40-1.60
1.20-1.40
1.15-1.20
1.10-1.15
1.05-1.10
1.00-1.05

边界必须明确且互不重叠。
超出区间的数据也要保存。

分别报告每组：

独立输入数量
布局比较数量
平均执行收益
中位数执行收益
95% 置信区间
负收益比例
平均减少的 padding blocks
平均交换对数

同时单独分析每次恰好只减少一个 block 的情况，
避免将每次交换降低的负载不同误认为
每个计算块的执行价值不同。

对于有条件的布局，同时记录原始 token skew
和 padded-row skew，作为额外诊断。

========================================
六、实验 B：包含真实迁移成本的净收益
========================================

这是本次实验最重要的部分。

从完全相同的当前布局、历史路由窗口、
模型权重以及后续请求序列出发，分别运行：

Freeze：保持当前布局，不再继续调整。
Aggressive：tau=0。
AERO：tau=1。
Conservative：tau=2。

使用当前真实的 IPC overlap 迁移机制。

不要用 sleep 模拟迁移。
不要只根据理论带宽计算迁移时间。
不要将交换对数直接当作最终物理迁移次数。

每个分支只能使用当前决策之前的历史路由数据。
后续负载只能用来验证收益，不能用于规划。

首先执行单次规划决策的对照实验。

在相同决策点运行不同策略，
完成本次调整后暂时冻结后续布局更新，
在完全相同的未来输入上测量累计执行时间。

未来观察长度设置为：

8、16、32、64、128、256、512 次 forward。

未来 forward 的输入批次必须固定且相同。
如果在线服务无法保证组成完全一致，
采用预先记录的固定 batch 顺序进行重放，
同时另外运行完整请求流服务实验。

计时从本次规划决策开始，
包含 CPU 规划、真实传输、权重安装、
同步等待以及后续推理。

保留当前迁移与下一次 forward 重叠的行为。

分别记录：

cpu_decision_ms
candidate_checks
planned_swap_pairs
committed_swap_pairs
changed_slots
actual_cross_gpu_tensor_bytes
stage_ms
commit_ms
active_map
migration_effective_forward
total_wall_time_ms

注意 stage_ms 通常只反映提交拷贝的时间，
commit_ms 可能包含等待和安装。
不要简单将二者相加作为完整迁移成本，
也不要从已经包含迁移的总时间中再次扣除它们。

主要计算：

benefit_vs_freeze(H)
    = T_freeze(H) - T_policy(H)

benefit_of_last_block(H)
    = T_tau1(H) - T_tau0(H)

benefit_of_one_more_level(H)
    = T_tau2(H) - T_tau1(H)

结果为正代表继续调整具有净收益，
结果为负代表进一步调整得不偿失。

计算每种布局首次获得持续正收益的观察长度。
若观测范围内未达到盈亏平衡，明确报告未达到。

========================================
七、实验 C：完整服务验证
========================================

恢复真实 AERO 调度器。

比较以下配置：

Identity
AERO tau=0
AERO tau=1
AERO tau=2

保持除停止条件以外的所有参数一致，
包括最小迁移对数 8、搜索预算 300、
暂存空间上限 1024 MiB 和自适应调度规则。

数据集：

Prover
BookCorpus-medium
Prover-BookCorpus alternating

首先每种配置运行一次 pilot。

如果实际布局存在足够差异，再进行至少 5 次
独立进程启动的配对实验，并轮换策略顺序。

每个配对组使用完全相同的输入文件、
token IDs、顺序、并发度、输出长度和初始布局。

正式实验以完成相同数量的请求作为比较单位。

报告：

Request throughput
Complete-service time
Mean/P95 TTFT
实际规划次数
实际提交次数
实际迁移字节
累计 CPU 规划时间
初始及后续 GPU-level padded-row imbalance
各状态占比
没有达到实际执行条件的计划数量

重点分析 tau=0 是否以更多规划和迁移成本，
换取了非常有限的负载改善。

若 tau=0 更好，如实保留并分析原因。
若没有显著差异，也如实报告。
不要根据结果选择性删除数据集和负样本。

========================================
八、绘图要求
========================================

Figure 1.
X 轴为 GPU-level imbalance ratio。
Y 轴为 mean execution-time saving。
展示近均衡时的边际执行收益。
给出 95% CI 和零基线。

Figure 2.
X 轴为 remaining removable blocks。
Y 轴为进一步交换所带来的执行时间收益。
重点展示 R=1 与 R=2 的区别。

Figure 3.
X 轴为迁移决策之后的 forward 数。
Y 轴为 cumulative net time saving。
绘制 Freeze、tau=0、tau=1、tau=2 的对比，
同时给出零收益水平线。

Figure 4.
三个真实工作负载上的停止策略对比。
同时展示 normalized throughput 和 migration volume。

使用适合计算机系统论文的简洁配色，
输出矢量 PDF、PNG 和完整绘图脚本。

统计置信区间时，以独立 captured case、
原始流或独立运行作为统计单位。
不能把同一个输入的 20 次 kernel 计时
视作 20 个独立工作负载。

========================================
九、最终交付
========================================

保存所有代码和原始实验数据。

建议包含：

capture_routes.py
generate_placements.py
replay_layer.py
benchmark_net_benefit.py
run_service_matrix.py
analyze_marginal.py
plot_marginal.py
README.md
experimental_manifest.json
raw_results/
figures/
summary.md

先完成 CPU 单元测试和最小 GPU smoke test，
再进行完整实验。

最终告诉我：

1. 边际收益递减是否在 A800 上复现。
2. 最后一个 block 是否通常值得继续消除。
3. 继续迁移需要多少 forward 才能收回调整成本。
4. 目前 AERO 容忍一个 block 的规则是否合理。
5. 哪些工作负载下更早停止或更晚停止更有效。
6. 哪些结论只能由固定布局重放支持，
   哪些结论已得到真实端到端实验支持。





   请基于当前 new-A800 分支及已部署的八卡 A800 vLLM 环境，
设计并完成 Prefill–Decode Routing Correlation
under Long Generation 实验。

该实验用于 AERO 论文 Observation 3，
回答 Prefill 阶段的专家路由信息在长输出场景下
是否仍然能够反映后续 Decode 的专家需求。

必须记录真实模型推理过程中产生的路由信息，
不得使用随机生成的专家分布代替真实路由。

本实验独立于服务吞吐实验。
允许为了准确采集路由而引入额外观测开销，
不要将本实验的运行时间作为 AERO 的正式性能结果。

========================================
一、阅读已有代码及数据
========================================

优先检查：

OEPLB/short_pd_9dataset_samesession.json

OEPLB/PREFILL_DECODE_CORRELATION_STUDY.md

benchmark/analysis/compute_pd_rho.py

OEPLB/vllm_a800/worker.py
OEPLB/vllm_a800/runtime.py
OEPLB/vllm_a800/policy.py
OEPLB/vllm_a800/client.py

同时检查现有的原始 routing trace 文件及数据集。

原有部分历史记录只有 forward_ids、
is_prefill 和 layer_hists。

这些汇总数据可以用于复核已有的 P/D 相关性结果，
但不能直接当作请求级 Decode 位置相关性数据。

本次需要重新采集带 request ID 和 token position
的路由信息。

新增代码统一放在：

OEPLB/vllm_a800/experiments/pd_length/

不要修改已有服务实验的默认逻辑。
不要直接修改安装好的 vLLM site-packages。
不要覆盖旧数据。

========================================
二、实验目标
========================================

回答以下问题。

1. 七个任务在当前 A800 模型上的 Prefill–Decode
   专家路由秩相关性分别是多少？

2. 当 Decode 长度从 32 增长至 512 或 1024 时，
   Prefill 与 Decode 的专家需求相关性如何变化？

3. 哪些任务能够长期保持较高相关性？
   哪些任务的专家需求随生成逐渐发生偏移？

4. 前期高频专家在后期 Decode 中有多少仍然活跃？

5. Prefill 路由统计作为后续专家需求的先验，
   其有效范围和局限性是什么？

不要预设相关性必然随长度降低，
也不要预设所有任务都具有较高相关性。

========================================
三、实验环境
========================================

单机八卡 A800。

模型优先采用当前已验证成功的 Qwen3-30B-A3B。

BF16
TP=8
EP=8
DP=1
PP=1
Top-k=8
128 routed experts per layer

通过模型配置读取实际 MoE 层数，
不要硬编码之前 Qwen3-235B-A22B 的 94 层。

使用当前已验证的 vLLM V1 eager execution。

关闭：

AERO migration
Native EPLB
Expert replication
Prefix caching
Speculative decoding
CUDA Graph
Async scheduling

固定 Identity 专家布局。

路由采集必须覆盖 Prefill 和 Decode 全部有效 token，
采样率为 100%。

禁止复用 AERO 只采集 Prefill 的默认过滤规则。
禁止使用最小 Prefill token 数过滤 Decode。

初始设置：

Concurrency=64 或 128
Max batched tokens=4096
Max model length=8192

如果显存不足，首先降低并发度。
保持各比较组的一致性，并记录最终设置。

使用 greedy decoding，temperature=0。

统一记录并固定 Qwen3 thinking mode、
chat template、tokenizer revision 和随机种子。

========================================
四、数据集
========================================

优先复现论文中的七个任务。

ARC-Challenge
ARC-Easy
CommonsenseQA
OpenBookQA
MMLU-QA
GSM8K
CMMLU

优先使用仓库中已有的数据集及 prompt。

检查目录：

NEW_PAPER/experiments/gb200_ep4_repro/datasets/

注意 ARC-C 与 ARC-E 必须使用各自真实的数据集。
不能用 ARC-E 代替 ARC-C。

如果缺少 ARC-C，先查找机器上的数据集缓存，
再从正式数据源获取对应的 Challenge subset。

检查题目及选项是否完整。
记录每个任务的数据来源、split、prompt 模板、
原始请求数量、去重后数量和 tokenizer 实际输入长度。

通过 token ID 或标准化文本哈希去重。
重复请求不能作为独立统计样本。

每个任务先运行 32 至 64 条请求的 pilot。
正式实验每个任务优先选择 256 条不同的请求。

若实际数据不足，则使用全部有效且不同的请求。

额外补充自然长输出任务：

1. Prover，要求完整证明。
2. BookCorpus，要求自然续写。
3. HumanEval，要求完整代码生成。
4. GSM8K，要求完整数学推理过程。

优先使用已经存在的数据。

不要为了达到输入长度而重复同一段 prompt 内容。
对于长输入验证，优先筛选原生长度足够的请求。

========================================
五、区分自然生成与强制生成
========================================

设置两类实验。

Experiment A：Natural generation。

允许模型正常生成 EOS。
max_tokens=1025。
ignore_eos=False。

记录每条请求实际生成的 token 数、
结束原因、是否被长度上限截断。

这是判断真实长输出相关性的主要实验。

Experiment B：Controlled-length generation。

使用相同的七个任务和相同的 prompt。

设置 ignore_eos=True，
根据算力采用 257、513 或 1025 个输出 token。

该实验用于控制输出长度并研究路由随位置的变化。

强制生成可能产生超出自然回答结束位置的内容，
因此该实验必须单独报告，
不能把强制生成结果解释为自然长回答的表现。

另外保留一组与旧论文设置尽可能相同的
最多 64 输出 token 实验，作为短输出参考。

当前 client.py 对 finish_reason=length
有固定检查逻辑，需要新增独立实验客户端，
支持 stop、length 等正常结束情况。

不要直接套用旧客户端导致所有自然 EOS
都被当作无效请求。

========================================
六、实现请求级路由采集
========================================

请基于当前 vLLM 版本检查实际源码。

优先通过独立 GPUModelRunner 子类实现，
参考现有 worker.py 中 _prepare_inputs 和
_model_forward 的接入方式。

在 forward 开始前保存：

request_id
num_computed_tokens
num_prompt_tokens
num_scheduled_tokens
当前请求在输入 batch 中的排列顺序

优先使用 router 的 set_capture_fn
在物理映射前采集 logical top-k expert IDs。

如果当前执行路径无法使用该接口，
可以使用现有 observe_triton 机制，
但必须证明固定 Identity 布局下采集到的 IDs
与逻辑专家 ID 完全一致。

不要为了启用其他路由返回功能，
擅自切换现有的 vLLM runner、
开启 prefix caching 或改变推理后端。

根据实际 token 位置划分 Prefill 与 Decode。

参考实现：

for req_id, done, prompt_len, scheduled in requests:
    for j in range(scheduled):
        pos = done + j

        if pos < prompt_len:
            phase = "prefill"
            decode_pos = 0
        else:
            phase = "decode"
            decode_pos = pos - prompt_len + 1

必须核实这些位置与 vLLM 实际展开的 token rows
严格对应，包括 chunked Prefill 和 mixed batches。

不能简单根据整个 batch 是否属于 Prefill
来划分所有 token。

一个 batch 内可能同时存在 Prefill 和 Decode。

注意第一个生成 token 通常由 Prefill 计算得到。

生成 513 个输出 token 时，通常只有 512 次
Decode token 输入对应的路由记录。

必须根据实际模型执行的位置统计，
禁止将生成长度直接等于 Decode 路由行数。

确保 warmup、dummy forward 和 profiling
不进入正式统计。

========================================
七、路由计数及数据结构
========================================

按请求、层和专家统计路由。

建议结构：

prefill_counts[request_id, layer, expert]

decode_counts[
    request_id,
    decode_window,
    layer,
    expert
]

每个 Decode 窗口长度为 32 tokens。

decode_window = (decode_pos - 1) // 32

完整记录：

1-32
33-64
65-96
97-128
129-160
...
481-512
...
993-1024

每个 token 选择 8 个专家，
对每个被选择的专家分别增加一次计数。

参考实现：

counts = np.bincount(
    topk_ids.reshape(-1),
    minlength=128
)

对于大规模数据，优先采用 GPU scatter_add、
分批聚合及压缩存储。

不要逐 token 执行 CPU 同步。
不要为每个 token 单独写磁盘文件。

优先保存每个请求每个窗口的直方图，
使用 uint32 或满足范围要求的整数类型，
并保存每个窗口实际包含的 token 数。

在 TP8/EP8 环境下验证各 worker 是否持有相同的
全局逻辑路由结果。

如果完全相同，仅记录一份。
如果只能看到局部专家，则按所有权进行无重复汇总。

避免将相同的全局 token 计数放大八倍。

对每个请求和每一层验证：

sum(prefill_counts) == actual_prefill_tokens * 8

sum(decode_window_counts)
    == valid_decode_tokens_in_window * 8

检查 top-k ID 范围、重复专家、
请求 ID 一致性和 token 位置连续性。

处理可能的重新计算及重复记录。
每个逻辑请求、绝对 token 位置、层
只能计入一次有效路由。

先对 4 至 8 个短请求进行单请求与混合批次验证。
通过后再开始正式采集。

========================================
八、相关性计算
========================================

主要采用与论文 Observation 3 一致的 Spearman
rank correlation。

每一个任务分别计算。

对第 j 个 Decode 窗口，
选择实际完整生成该窗口的请求集合 S_j。

使用完全相同的请求集合，计算：

P[layer, expert]
    = sum(prefill_counts[request] for request in S_j)

D[layer, expert]
    = sum(decode_counts[request, j] for request in S_j)

对每层的 128 个专家计算秩相关系数。

参考代码：

import numpy as np
from scipy.stats import spearmanr

def layer_spearman(prefill, decode):
    values = []

    for p, d in zip(prefill, decode):
        if np.ptp(p) == 0 or np.ptp(d) == 0:
            values.append(np.nan)
            continue

        rho = spearmanr(p, d).statistic
        values.append(rho)

    return np.asarray(values)

rho_layers = layer_spearman(P, D)
mean_rho = np.nanmean(rho_layers)
strong_layers = np.sum(rho_layers >= 0.7)

Spearman 对相同计数采用平均秩。

常数向量标记为不可计算，
不能人为设为 0 或 1。

主结果必须使用原始逻辑专家路由计数。
不要对专家 token 数进行 padding 后再计算
Prefill–Decode 路由相关性。

当前实验关注的是路由需求的一致性。

========================================
九、避免长输出中的样本选择偏差
========================================

这是非常重要的实验要求。

对于每个后期 Decode 窗口，只保留完整到达该窗口
的请求集合 S_j。

同时使用 S_j 重新计算：

1. Prefill 分布。
2. Decode 1-32 的早期分布。
3. 当前后期 Decode 窗口分布。

计算：

rho_early_matched
rho_late_matched

delta_rho =
    rho_late_matched - rho_early_matched

这样可以区分同一批请求发生的专家需求偏移，
以及短请求提前结束造成的请求组成变化。

若样本量允许，另外构造固定请求集合：

所有完整生成至少 256 个 Decode tokens 的请求。
所有完整生成至少 512 个 Decode tokens 的请求。

对这些固定集合分别绘制完整的相关性变化曲线。

每个窗口必须报告：

总请求数
完整到达该窗口的请求数
请求覆盖率
有效 MoE 层数
平均 Spearman rho
rho 的中位数
rho >= 0.7 的层数及比例
与相同请求早期 Decode 相比的变化

自然生成实验中，某些选择题可能只生成很短的回答。

如果某一窗口不足 30 个独立请求，
将该窗口标记为探索性结果，
不对该数据集作强结论。

若没有足够的自然长输出请求，应当明确报告。
禁止通过重复已有请求扩大独立样本数量。

========================================
十、补充热点专家一致性指标
========================================

Spearman 反映全部专家的排序一致性。

额外计算最热专家集合之间的重合程度，
进一步验证 Prefill 对迁移规划的实际意义。

分别计算 Top-8 和 Top-16 hottest experts。

对每个层：

hot_prefill = topk(P, k)
hot_decode = topk(D, k)

overlap =
    len(hot_prefill & hot_decode) / k

记录排序边界的并列情况。
提前确定一致的并列处理方式。

同时可以计算 Decode token coverage。

coverage =
    D[hot_prefill].sum() / D.sum()

该值代表 Prefill 中最热的若干专家
在后续 Decode 中仍然承担多少比例的路由负载。

将其与均匀分布对应的 k/128 参考值一起展示。

如需研究放置价值，可额外计算固定布局下
Prefill 和 Decode 的 GPU-level imbalance，
但不要混入主要的专家级相关性结果。

========================================
十一、统计分析
========================================

使用请求作为主要 bootstrap 重采样单位。

对每个任务及 Decode 窗口：

1. 对有效请求 ID 有放回地抽样。
2. 重新汇总 Prefill 和 Decode 的专家计数。
3. 重新计算每层 Spearman 相关系数。
4. 对有效层取平均。
5. 重复 1000 至 2000 次。
6. 给出 95% bootstrap CI。

同一批请求的早期与后期差异采用配对 bootstrap。

不能将模型中的 48 个 MoE 层简单视为
48 次独立实验。

同时报告不同输入顺序或请求子集的稳定性。

========================================
十二、绘图
========================================

Figure 1：七个任务的 P/D 相关性变化。

X 轴为 Decode token position。
Y 轴为 Mean Spearman correlation。
每个数据集一条曲线。

必要时采用两个面板，
避免七条曲线及置信区间过度拥挤。

Figure 2：相关性热力图。

Y 轴为任务名称。
X 轴为 Decode token intervals。
颜色为 mean Spearman rho。

所有任务使用统一颜色范围。
样本不足或不存在的数据标记为空缺，
不能使用零值进行填充。

Figure 3：真实长输出任务的相关性变化。

分别展示 GSM8K、Prover、BookCorpus、HumanEval。
使用自然生成数据。

Figure 4：热点专家保留情况。

X 轴为 Decode position。
Y 轴为 Top-16 expert overlap
或 Decode token coverage。

补充一个请求覆盖率图或表格，
使读者能够判断长输出区域的数据可靠性。

自然生成与强制生成结果必须分开展示。

所有图输出矢量 PDF、高清 PNG 及绘图代码。

========================================
十三、结果及交付
========================================

生成以下内容：

capture_pd_routes.py
pd_worker.py
run_pd_length.py
validate_pd_counts.py
analyze_pd_correlation.py
plot_pd_correlation.py

dataset_manifest.json
environment.json
raw_counts/
per_request_lengths.csv
correlation_by_window.csv
correlation_by_layer.csv
matched_cohort_results.csv
hot_expert_overlap.csv
figures/
summary.md
README.md

最终给出以下分析：

1. 七个任务的短输出 P/D 相关性是多少？
2. 哪些任务在 256、512、1024 token 时仍然有效？
3. 同一批请求的 P/D 相关性是否随 Decode 推进而降低？
4. 热点专家集合是否仍然具有较高重合率？
5. Prefill 最热专家在 Decode 中承担多少实际路由负载？
6. 哪些结果支持仅在 Prefill 采集路由需求？
7. 哪些结果体现该设计的适用边界？
8. 是否存在任务在长输出时相关性显著降低？
9. 自然生成和强制生成之间有何差异？

当前 A800 的 Qwen3-30B-A3B 数据必须作为独立的
跨模型验证结果。

不得直接与之前 Qwen3-235B-A22B 的 94 层结果
混合求平均，也不得将新结果标记为原模型测量结果。

先完成小规模正确性验证，再运行正式实验。
