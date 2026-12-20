# v3-01 故障暂停

- 代码 SHA 见 summary.csv，官方模型 `e815299b0bcbac849fa540c768ef21845365c9eb`，FP8 索引 SHA-256 `a2c5d238ab1e8301a117336e9797e0d3551cb8f6dc9dc787318b23d8f54c9248`。
- SGLang 0.5.6.post2、torch 2.9.1+cu129、sgl-kernel 0.3.19 原版 precise-math SM103a 现场构建 SHA-256 `a97a0d2e644eee5aba2248eb7c6f27ed7665ea5d9626be03758cd61f5291405a`、Triton 3.5.1/CUDA 12.9.86 ptxas、DeepEP 1.2.1、DeepGEMM。镜像摘要和物理型号待平台确认，八卡实测 SM 10.3。
- TP=EP=DP=8，PP=1，DeepEP normal，FP8 DeepGEMM，trtllm_mla 注意力，关闭 CUDA Graph 及前缀缓存，明确关闭共享专家融合。每卡 4096 MiB 暂存。模型 strict 和 EP8 预编译均通过。
- 05:15:55–05:22:06 UTC pilot。Identity 两次均有效，2048/2048 请求输出完全相同，串行探针前后与跨组一致。AERO 2048/2048 返回、零请求错误，但迁移前探针与 Identity 4/4、迁移后 3/4；并发输出与 Identity 1919/2048（93.70%）。AERO 12 个窗口、131 个采样前向、7 次搜索、1879 对计划/下发/实际提交、7 次实际提交、0 暂存跳过。所有 rank 的 V3 路由层 3–60、top-8、共享专家隔离、实时 FP8 权重和尺度视图审计通过。串行输出不一致，AERO 运行判无效，未生成有效性能数据；实际提交计数保留供排错，不能宣称正确迁移。
- 原生动态 EPLB 和正式 main 尚未执行。私有日志保留，正在核查迁移前后真实参数字节、布局及探针 logprob，不能自行归因于浮点算术。
