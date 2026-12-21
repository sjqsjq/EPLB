# Qwen 短输出 Prefill / Decode 路由相关性

2026-12-21 06:49:12–06:50:51 UTC，B300 674c361，Qwen3-235B-A22B-FP8 权重 39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35，使用 [正式服务](../q235-prefill-01/provenance.md) 的旧版 SGLang 0.5.6.post2、torch 2.9.1+cu129、DeepEP normal、FP8 DeepGEMM、TP8/DP8/EP8、Identity 单副本、初始映射固定。设备仍报告 NVIDIA L20D，物理 B300 与镜像摘要待平台核实。独立运行时副本仅添加原生 per_pass recorder 阶段元数据，补丁后 recorder SHA-256 16072e3f8a04c9df1bb8cdeab1860e72e6d87afb6794b0c090e6db7163bb8f4a。禁用 overlap schedule、前缀缓存与 CUDA Graph，分块上限 16384，单次模型加载，三个任务每组各 32 请求批次。只测路由，不测系统吞吐或任务准确率。

任务来源为官方 Hugging Face 数据集测试 parquet，原冻结 revision、文件 SHA-256、每任务输入摘要及计数见 summary.csv。ARC-C 取自 allenai/ai2_arc 的 ARC-Challenge，OBQA 取自 allenai/openbookqa main，GSM8K 取自 openai/gsm8k main。按 floor(i*N/32) 选择 32 个测试集行，使用问题及选择项构造原生聊天模板，保留真实不同输入长度（ARC-C 45–104、OBQA 38–85、GSM8K 47–145 token）。温度 0、ignore_eos=True、max_new_tokens=64。三个任务分别启动、停止、dump recorder，任务之间无其他请求。全部 96 个响应检查实际 64 个输出 token、输入长度及零缓存命中。

逐八 rank 审核原生 select-experts histogram、实际非填充 token 行、纯 EXTEND/DECODE/IDLE 模式、每层 top-8 总量、固定 Identity 映射与 forward ID 对齐。每任务两次有有效行的 EXTEND forward、63 次 DECODE forward，D 计数只含生成首 token 之后的 63 个实际前向。每任务 P/D 使用同一批请求。全程无动态重排或在线 AERO 提交。对每任务每层两个 128 维逻辑专家计数向量计算 Spearman（并列用平均秩），对含零的全专家向量执行，保留每层结果。独立重读八 rank dump，重新累计并以 NumPy corrcoef 和 SciPy rankdata 复算全部 282 个系数，与原统计一致。

| 任务 | 请求 | 真 P token | 真 D token | 实际输出 token | 层平均 Spearman | 层中位数 | 层最小/最大 |
|---|---:|---:|---:|---:|---:|---:|---|
| ARC-C | 32 | 2222 | 2016 | 2048 | 0.77376 | 0.76982 | 0.63463 / 0.86669 |
| OBQA | 32 | 1765 | 2016 | 2048 | 0.74589 | 0.74887 | 0.61601 / 0.84157 |
| GSM8K | 32 | 2666 | 2016 | 2048 | 0.77611 | 0.77321 | 0.61606 / 0.90769 |

这些任务层级聚合相关系数整体为正且较高，仍有各层差异。尚未代表其他任务、长输出负载或单请求层级关联；不据此直接推断 Prefill-only 策略的吞吐收益。windows.csv 含三个任务各 94 层的 Spearman 及脱敏的任务聚合专家计数向量（按逻辑专家 0–127 排列，竖线分隔），不含逐请求或逐前向路由。原始请求、响应、录制 dump 和数据文件只保留在私有目录。

复现需预先固定三套 parquet 及摘要，放置 private/pd-dataset-cache/<task>.json（repo/revision/file/path/rows/sha256），使用原模型与已验收参考会话，执行 B300/pd_capture_legacy.py --root "$AERO_ROOT" --until "$END_UTC" --session 新的 q235-pd-short-* --count 32。源于原节点数据，不依赖其他分配。
