# AERO · B300 单机八卡实验

本分支用于 HPDC 评估。八卡使用上限为 **48 小时墙钟时间，合计 384 GPU·h**。从实际分配开始计时，准备、编译、失败重试和归档都计算在内。无需用完额度。容器由机器对接人提供。

## 交给平台的环境需求

- Linux x86_64，单机 8 张 GPU 供一个作业使用。容器内可使用全部 8 卡、NVLink P2P、CUDA IPC、NCCL 和 Gloo。本机多进程可互联，建议共享内存 64 GiB 或以上。
- [官方镜像](https://hub.docker.com/layers/lmsysorg/sglang/v0.5.6.post2/images/sha256-8c5dd4028551e5bf228551d1656cada22d9686408c7cdbbe1948aecd95a99010) `lmsysorg/sglang:v0.5.6.post2`，linux/amd64 摘要 `sha256:8c5dd4028551e5bf228551d1656cada22d9686408c7cdbbe1948aecd95a99010`。保留镜像 CUDA 开发工具链、DeepEP 和 DeepGEMM。
- [SGLang 0.5.6.post2](https://pypi.org/project/sglang/0.5.6.post2/) 配 PyTorch 2.9.1、sgl-kernel 0.3.19、Transformers 4.57.1、FlashInfer 0.5.3。AERO 接入使用本分支的 OEPLB/src 和 B300/patch_sglang.py。
- 需要一个容器内可写、重启后保留的 SSD 目录，建议至少 600 GiB 可用空间。模型、编译缓存、日志和结果放到这里。可访问 GitHub、PyPI 和 Hugging Face。无需预装模型。
- 主模型为 [Qwen/Qwen3-235B-A22B-FP8](https://huggingface.co/Qwen/Qwen3-235B-A22B-FP8)。TP=DP=EP=8、PP=1、DP Attention、DeepEP normal、DeepGEMM。基线和 AERO 使用相同推理后端。

## 实验入口

[安装及验收](INSTALL.md) · [服务器 AI 执行手册](../AGENTS.md) · [实验矩阵](EXPERIMENTS.md) · [结果目录](results/)

先验证 Identity 重复性、AERO 实际提交以及原生 EPLB 重排，再做单域与换域服务实验，随后对比固定窗口和自适应调度、长输出与 EP4/EP8。先保留完整原始记录，再判断 B300 适合作为主平台还是补充平台。

- [双方交接与问题记录](COMMUNICATION.md)
- [服务配置与运行日志核对](engine.py)
- [固定长度的测试请求构造](workload.py) 和 [流式服务测量](client.py)

Git 只上传脱敏汇总和必要配置。请求、模型、原始日志、机器标识、访问凭据保留在服务器。未实际运行的配置不得当作实验结果。
