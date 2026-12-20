# B300 实验核对

包含 41 次完整运行、10 个条件匹配的实验块和 61 组比较。
其中 0 个块缺少 Identity，0 组比较存在跨运行串行探针差异。
有 0 次运行带有审计提醒，请核查本地日志。

吞吐提升按方法吞吐量除以基准吞吐量后减一计算。延迟降幅以基准为分母。空白表示未测量或不可计算。并发输出一致率按请求序号与输出 token 哈希计算。repeat 对 Identity 的一致率用于判断相同基线重复运行时的波动。服务指标只计正式请求流，服务端审计覆盖整次启动，可能包含预热与探针。失败或尚未完成的运行未计入，单个实验块不能证明可重复性。

- q235 · deepep-fp8 · 权重版本 `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35` · 索引 SHA-256 `e03d4abec9611fca05844d2c8b5a08318ddc3c86acfb9481a0ef5692bf76e6d6` · 代码 `0fc3c850b75b02ab8f97f0f0289a4cde7578774f`

## 各模型的配对吞吐增幅

先在每个块内计算增幅，再按相同条件统计。每行只计两种方法都已完成的块。最小值和最大值给出实测范围。验收组与重复基线不计入此表。

| 模型 | 套件 | 负载 | EP | 方法 / 基准 | 配对块数 | 最小值 | 中位数 | 最大值 |
|---|---|---|---:|---|---:|---:|---:|---:|
| q235 | prefill | book | 8 | aero / eplb | 3 | +9.92% | +10.57% | +11.87% |
| q235 | prefill | book | 8 | aero / static | 3 | +6.26% | +6.75% | +6.86% |
| q235 | prefill | book | 8 | aero / identity | 3 | +5.92% | +6.18% | +6.38% |
| q235 | prefill | book | 8 | eplb / static | 3 | -5.02% | -3.46% | -2.79% |
| q235 | prefill | book | 8 | eplb / identity | 3 | -5.09% | -3.79% | -3.64% |
| q235 | prefill | book | 8 | static / identity | 3 | -0.87% | -0.34% | -0.08% |
| q235 | prefill | prover | 8 | aero / eplb | 3 | +10.21% | +10.24% | +10.72% |
| q235 | prefill | prover | 8 | aero / static | 3 | +1.23% | +1.43% | +1.45% |
| q235 | prefill | prover | 8 | aero / identity | 3 | +7.25% | +7.37% | +8.09% |
| q235 | prefill | prover | 8 | eplb / static | 3 | -8.37% | -8.15% | -7.99% |
| q235 | prefill | prover | 8 | eplb / identity | 3 | -2.71% | -2.58% | -2.38% |
| q235 | prefill | prover | 8 | static / identity | 3 | +5.74% | +6.07% | +6.54% |
| q235 | prefill | switch | 8 | aero / eplb | 3 | +7.70% | +8.67% | +9.14% |
| q235 | prefill | switch | 8 | aero / static | 3 | -0.64% | -0.06% | +0.48% |
| q235 | prefill | switch | 8 | aero / identity | 3 | +2.85% | +2.95% | +2.99% |
| q235 | prefill | switch | 8 | eplb / static | 3 | -8.04% | -7.94% | -7.75% |
| q235 | prefill | switch | 8 | eplb / identity | 3 | -5.63% | -5.27% | -4.50% |
| q235 | prefill | switch | 8 | static / identity | 3 | +2.51% | +3.01% | +3.52% |

## 逐块核对

| 模型 | 实验 | 负载 | EP | 输入/输出 | 并发 | 组号 | 方法 / 基准 | 吞吐提升 | 并发输出一致率 | 探针差异数 |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | aero / eplb | +7.42% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | aero / static | -7.63% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | aero / identity | -6.19% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | eplb / static | -14.01% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | eplb / identity | -12.66% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | static / identity | +1.57% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | repeat / identity | +0.27% | 100.00% | 0 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 1 | aero / eplb | +9.92% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 1 | aero / static | +6.86% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 1 | aero / identity | +5.92% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 1 | eplb / static | -2.79% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 1 | eplb / identity | -3.64% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 1 | static / identity | -0.87% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 2 | aero / eplb | +10.57% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 2 | aero / static | +6.75% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 2 | aero / identity | +6.38% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 2 | eplb / static | -3.46% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 2 | eplb / identity | -3.79% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 2 | static / identity | -0.34% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 3 | aero / eplb | +11.87% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 3 | aero / static | +6.26% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 3 | aero / identity | +6.18% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 3 | eplb / static | -5.02% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 3 | eplb / identity | -5.09% | 100.00% | 未测 |
| q235 | prefill | book | 8 | 1024/1 | 128 | 3 | static / identity | -0.08% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 1 | aero / eplb | +10.24% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 1 | aero / static | +1.43% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 1 | aero / identity | +7.25% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 1 | eplb / static | -7.99% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 1 | eplb / identity | -2.71% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 1 | static / identity | +5.74% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 2 | aero / eplb | +10.21% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 2 | aero / static | +1.23% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 2 | aero / identity | +7.37% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 2 | eplb / static | -8.15% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 2 | eplb / identity | -2.58% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 2 | static / identity | +6.07% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 3 | aero / eplb | +10.72% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 3 | aero / static | +1.45% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 3 | aero / identity | +8.09% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 3 | eplb / static | -8.37% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 3 | eplb / identity | -2.38% | 100.00% | 未测 |
| q235 | prefill | prover | 8 | 1024/1 | 128 | 3 | static / identity | +6.54% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 1 | aero / eplb | +8.67% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 1 | aero / static | -0.06% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 1 | aero / identity | +2.95% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 1 | eplb / static | -8.04% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 1 | eplb / identity | -5.27% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 1 | static / identity | +3.01% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 2 | aero / eplb | +9.14% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 2 | aero / static | +0.48% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 2 | aero / identity | +2.99% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 2 | eplb / static | -7.94% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 2 | eplb / identity | -5.63% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 2 | static / identity | +2.51% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 3 | aero / eplb | +7.70% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 3 | aero / static | -0.64% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 3 | aero / identity | +2.85% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 3 | eplb / static | -7.75% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 3 | eplb / identity | -4.50% | 100.00% | 未测 |
| q235 | prefill | switch | 8 | 1024/1 | 128 | 3 | static / identity | +3.52% | 100.00% | 未测 |
