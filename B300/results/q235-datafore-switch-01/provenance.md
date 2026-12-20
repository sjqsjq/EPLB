# Qwen3-235B-A22B-FP8 · DataFore-style 换域

2026-12-20 15:17:32–15:20:55 UTC。单次补充实验，复用 [q235-prefill-01](../q235-prefill-01/provenance.md) 的已验收模型与环境。模型提交、B300 实际代码提交和输入流摘要见 summary.csv。物理型号和镜像摘要未确认。SGLang 0.5.6.post2、DeepEP normal、FP8 DeepGEMM、TP8/DP8/EP8、PP1、每卡每层 16 个专家、无冗余、禁用前缀缓存及 CUDA Graph、固定种子 42，独立重启并预热。8192 条冻结请求，1024 输入、1 输出，并发 128。统计整流服务时间，保留私有原始日志。

共用 [独立源码标定画像](../q235-calibration-01/provenance.md)，与正式输入跨域。使用 B300/qwen_static.py 生成静态布局，以 B300/qwen_extra.py --method datafore --scenario switch --calibration q235-calibration-01 加原根目录、截止时间和全新会话运行。布局 SHA-256 为 898b78b218f20282db673febc5474a029a1d1a61a06a24a7b6a78709318b3867。按每层逻辑路由总数降序，依次分配给未满 16 且负载最小的卡，同值先选较小编号。按簇内最小逻辑专家编号重排各簇，簇内按编号升序。建表 0.022 s。该变体使用容量约束贪心，不主张完全复现原论文。本次 GPU 组与另一个基线的单核低优先级 CPU 建表部分重叠，未并发下载、编译或其他 GPU 服务。

62.284 请求/秒，P95 TTFT 2093.35 ms，相对历史 Identity 和完整 AERO 中位数分别为 −0.064%、−2.926%。与三块 Identity 的输出匹配分别为 8192、8192、8192 条（每块 8192 条）。八 rank 加载后主机和设备映射与预定布局一致，静态运行无迁移。

pairs.csv 逐块列出历史对照。summary.csv 中的变化按本次吞吐除以原三块各方法的吞吐中位数再减一计算。非同期，不用于同块显著性推断。输出匹配指本条请求的单 token 哈希，不能证明多 token 或任务准确率等价。
