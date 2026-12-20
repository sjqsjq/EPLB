# GLM-5.3 原生 EP8 路由与离线回放

2026-12-20 12:28:44–12:31:39 UTC，代码 0f65ad112d396f4c407be31af0a89e47e14e901f。模型、软硬件与镜像限制见 [原生服务](../glm53-01/provenance.md)。首次 EP8 采集启动管理接口返回 HTTP 403，未采到路由。第二次使用独立服务的管理认证，三次管理操作均返回 HTTP 200。独立 recorder 补丁后的文件 SHA-256 为 143904e8e07a3ef12e4b24800cbbbdb697bb6d1436563ddb22a6f5503a65cf4a。未加载 AERO 和 EPLB。

- 按 REPLAY.md 使用 capture_modern.py，SGLang 1.0.1，TP8、EP8、注意力 DP8、注意力 TP1、CP1，DeepEP normal、MoE runner auto，关闭共享专家融合、通用 CUDA Graph 和前缀缓存。每组分块 2048。采集期间的时延不作性能数据。
- 固定连续换域 2048 请求、1024/1、并发 128，全部完成、零错误。请求流 SHA-256 为 d640775a0c3c1ffe1861290314cf76c94fb73af389298835bac6d4f0a3ea8226。八个 rank 各产生一个私有记录。转换核对第 3–77 层各自 top-8 计数、稠密层零计数和 DP 切片，按映射恢复逻辑专家，共 129 个有效前向、零省略，2097152 个输入 token。原始路由及请求留在私有盘，转换文件摘要见 replay_tokens.json。
- 使用 replay_routes.py 的 --fit-forwards 16 --budget 300 --token-proxy。仅前 16 次规划，后 113 次按时间顺序留出。模拟计划 300 对。各层峰值之和拟合下降 20.44%，留出下降 5.45%，留出最差层峰均比从 1.7874 降到 1.5546。采集文件不含逐次实测对齐，因此只报 token 代理量。没有执行迁移，不能转作填充工作量或吞吐收益。
