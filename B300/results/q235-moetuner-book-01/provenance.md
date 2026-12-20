# Qwen3-235B-A22B-FP8 · MoETuner-style（min-max ILP 变体） BookCorpus

2026-12-20 15:35:49–15:39:23 UTC。单次补充实验，复用 [q235-prefill-01](../q235-prefill-01/provenance.md) 的已验收模型与环境。模型提交、B300 实际代码提交和输入流摘要见 summary.csv。物理型号和镜像摘要未确认。SGLang 0.5.6.post2、DeepEP normal、FP8 DeepGEMM、TP8/DP8/EP8、PP1、每卡每层 16 个专家、无冗余、禁用前缀缓存及 CUDA Graph、固定种子 42，独立重启并预热。8192 条冻结请求，1024 输入、1 输出，并发 128。统计整流服务时间，保留私有原始日志。

共用 [独立源码标定画像](../q235-calibration-01/provenance.md)，与正式输入跨域。使用 B300/qwen_static.py 生成静态布局，以 B300/qwen_extra.py --method moetuner --scenario book --calibration q235-calibration-01 加原根目录、截止时间和全新会话运行。布局 SHA-256 为 acb8321fc4d45d8d3b50376508ab809ed11e83014cb84e8caec0b030ceddd7eb。逐层最小化 8 个等容量集群的最大路由总数，0/1 整数分配，最热专家固定在首个集群作对称消除。用最小成员编号排序后静态分配，未单独优化拓扑。SciPy 1.16.3 milp，单核求解 152.38 秒，目标相对间隙 0.2%，每层限 3 秒。94 层均有整数可行解，其中 21 层限时退出，最大报告相对间隙 1.3352%。保留可行解，不能宣称全局最优或完整复现原论文。

61.825 请求/秒，P95 TTFT 2096.84 ms，相对历史 Identity 和完整 AERO 中位数分别为 +0.040%、−5.687%。与三块 Identity 的输出匹配分别为 8192、8192、8192 条（每块 8192 条）。八 rank 加载后主机和设备映射与预定布局一致，静态运行无迁移。

pairs.csv 逐块列出历史对照。summary.csv 中的变化按本次吞吐除以原三块各方法的吞吐中位数再减一计算。非同期，不用于同块显著性推断。输出匹配指本条请求的单 token 哈希，不能证明多 token 或任务准确率等价。
