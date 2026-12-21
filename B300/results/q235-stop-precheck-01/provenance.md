# 停止阈值的独立 CPU 预核查

2026-12-21 06:39/06:52 UTC 首次探索，07:03 UTC 用源码 qwen_stop_precheck.py 复核并脱敏归档。旧 [Qwen 标定](../q235-calibration-01/provenance.md) 八个真实填充窗口及 [短输出三任务](../q235-pd-short-01/provenance.md) 的原生 Prefill 路由。用同一 planner 源码只替换允许残留整块阈值 t=0/1/2（选择 remaining>t，重入 residual≥(t+1)×block），最小有效改善一块、300 步搜索不变。每窗从真实原布局开始。校验标定快照拼接 SHA-256 699a31171c44d3e3a32cfc789feb548c5af32522d863deb0464215462040cd79，默认方案逐窗复现。

recorded_padded 类别直接使用八份实际填充工作量。三档均累计 2400 步、2969 次检查、2373 对交换计划，原峰值和 228683904、规划后 202294144，全部结果相同。300 步先耗尽。

computed_padding_proxy 类别先将每任务原生 recorder 的八 rank EXTEND 逻辑专家计数按有效前向汇总，再逐前向逐专家按已验证的实际 128 对齐量上取整相加。它是根据真实路由计算的填充代理，未直接观察该 P/D 会话的 DeepEP 填充行，不能等同实测 padding。每任务只拟合本任务两次真实 Prefill 前向，原映射为 Identity。ARC-C 的 0/1/2 步数 300/269/228，OBQA 300/264/205，GSM8K 300/300/289，证明低负载代理上阈值可区分计划。此处没有部署新映射或实际迁移，也未计时或宣称线上收益。端到端探索选择历史在 300 步前停止比例较高的 Prover 多 token 冻结流。

复现使用 B300/qwen_stop_precheck.py --calibration 原 q235-calibration-01 私有目录 --pd 原 q235-pd-short-01 私有目录 --out 新私有目录。只发布逐窗聚合统计，原始快照与路由保持私有。
