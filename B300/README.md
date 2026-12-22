# AERO · B300 单机八卡实验

**12 月 22 日更新。** 本轮使用[追加一天的双段运行手册](EXTENSION.md)及 LOCAL-043。旧截止与旧矩阵只供历史复核。后续禁用四段换域，使用已经冻结的 Prover → BookCorpus 双段。

## 历史记录

本分支用于 HPDC 评估。八卡使用上限为 **48 小时墙钟时间，合计 384 GPU·h**。从实际分配开始计时，准备、编译、失败重试和归档都计算在内。无需用完额度。容器由机器对接人提供。

## 交给平台的环境需求

- Linux x86_64，单机 8 张 GPU 供一个作业使用。容器内可使用全部 8 卡、NVLink P2P、CUDA IPC、NCCL 和 Gloo。本机多进程可互联，建议共享内存 64 GiB 或以上。
- [官方镜像](https://hub.docker.com/layers/lmsysorg/sglang/v0.5.6.post2/images/sha256-8c5dd4028551e5bf228551d1656cada22d9686408c7cdbbe1948aecd95a99010) `lmsysorg/sglang:v0.5.6.post2`，linux/amd64 摘要 `sha256:8c5dd4028551e5bf228551d1656cada22d9686408c7cdbbe1948aecd95a99010`。保留镜像 CUDA 开发工具链、DeepEP 和 DeepGEMM。
- [SGLang 0.5.6.post2](https://pypi.org/project/sglang/0.5.6.post2/) 配 PyTorch 2.9.1、sgl-kernel 0.3.19、Transformers 4.57.1、FlashInfer 0.5.3。AERO 接入使用本分支的 OEPLB/src 和 B300/patch_sglang.py。
- 需要一个容器内可写、重启后保留的 SSD 目录，四模型建议预留 3 TiB，实际按四份 metadata.json 的 download_bytes 之和加缓存和编译余量核算。模型、编译缓存、日志和结果放到这里。可访问 GitHub、PyPI 和 Hugging Face。无需预装模型。
- 论文版环境只用于 [Qwen3-235B-A22B-FP8](https://huggingface.co/Qwen/Qwen3-235B-A22B-FP8) 和 [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3)。两者各自固定模型版本，TP=DP=EP=8，PP=1，DP Attention、DeepEP normal 和 DeepGEMM。
- 请平台另备一个覆盖 [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) 和 [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) 的新版 SGLang 环境，挂载同一持久盘，按 [新版运行手册](NEW_MODELS.md) 核对镜像、模型注册和实际算子。两种环境串行使用八卡。

## 实验入口

先运行 `python3 B300/campaign.py plan`，再读 [服务器 AI 手册](../AGENTS.md)、[安装](INSTALL.md)、[实验矩阵](EXPERIMENTS.md) 和 [双方留言](COMMUNICATION.md)。先完成四模型首轮，再补主模型配对块、固定窗口和自适应调度、长输出或 EP4/EP8。新架构有原生测试入口和[离线回放](REPLAY.md)，在线迁移须先完成现场适配与正确性验证。

结果放在 [results](results/) 下的独立会话目录。Git 只上传脱敏汇总和必要配置。请求、模型、原始日志、机器标识、访问凭据保留在服务器。未实际运行的配置不得当作实验结果。
