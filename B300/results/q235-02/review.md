# B300 实验核对

包含 17 次完整运行、4 个条件匹配的实验块和 25 组比较。
其中 0 个块缺少 Identity，0 组比较存在跨运行串行探针差异。
有 0 次运行带有审计提醒，请核查本地日志。

吞吐提升按方法吞吐量除以基准吞吐量后减一计算。延迟降幅以基准为分母。空白表示未测量或不可计算。并发输出一致率按请求序号与输出 token 哈希计算。repeat 对 Identity 的一致率用于判断相同基线重复运行时的波动。服务指标只计正式请求流，服务端审计覆盖整次启动，可能包含预热与探针。失败或尚未完成的运行未计入，单个实验块不能证明可重复性。

- q235 · deepep-fp8 · 权重版本 `39eb2b067ea6b8e3e1dd97d3cd0c7ffeaf3e1a35` · 索引 SHA-256 `e03d4abec9611fca05844d2c8b5a08318ddc3c86acfb9481a0ef5692bf76e6d6` · 代码 `39177d846a9f83a49dac38494f1d14b100b0d54f`

## 各模型的配对吞吐增幅

先在每个块内计算增幅，再按相同条件统计。每行只计两种方法都已完成的块。最小值和最大值给出实测范围。验收组与重复基线不计入此表。

| 模型 | 套件 | 负载 | EP | 方法 / 基准 | 配对块数 | 最小值 | 中位数 | 最大值 |
|---|---|---|---:|---|---:|---:|---:|---:|
| q235 | main | book | 8 | aero / eplb | 1 | +1.96% | +1.96% | +1.96% |
| q235 | main | book | 8 | aero / static | 1 | -3.17% | -3.17% | -3.17% |
| q235 | main | book | 8 | aero / identity | 1 | -7.81% | -7.81% | -7.81% |
| q235 | main | book | 8 | eplb / static | 1 | -5.03% | -5.03% | -5.03% |
| q235 | main | book | 8 | eplb / identity | 1 | -9.58% | -9.58% | -9.58% |
| q235 | main | book | 8 | static / identity | 1 | -4.79% | -4.79% | -4.79% |
| q235 | main | prover | 8 | aero / eplb | 1 | +13.82% | +13.82% | +13.82% |
| q235 | main | prover | 8 | aero / static | 1 | +0.22% | +0.22% | +0.22% |
| q235 | main | prover | 8 | aero / identity | 1 | +1.71% | +1.71% | +1.71% |
| q235 | main | prover | 8 | eplb / static | 1 | -11.95% | -11.95% | -11.95% |
| q235 | main | prover | 8 | eplb / identity | 1 | -10.64% | -10.64% | -10.64% |
| q235 | main | prover | 8 | static / identity | 1 | +1.49% | +1.49% | +1.49% |
| q235 | main | switch | 8 | aero / eplb | 1 | +6.19% | +6.19% | +6.19% |
| q235 | main | switch | 8 | aero / static | 1 | -3.95% | -3.95% | -3.95% |
| q235 | main | switch | 8 | aero / identity | 1 | -8.50% | -8.50% | -8.50% |
| q235 | main | switch | 8 | eplb / static | 1 | -9.54% | -9.54% | -9.54% |
| q235 | main | switch | 8 | eplb / identity | 1 | -13.83% | -13.83% | -13.83% |
| q235 | main | switch | 8 | static / identity | 1 | -4.74% | -4.74% | -4.74% |

## 逐块核对

| 模型 | 实验 | 负载 | EP | 输入/输出 | 并发 | 组号 | 方法 / 基准 | 吞吐提升 | 并发输出一致率 | 探针差异数 |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| q235 | main | book | 8 | 1024/32 | 128 | 1 | aero / eplb | +1.96% | 39.53% | 未测 |
| q235 | main | book | 8 | 1024/32 | 128 | 1 | aero / static | -3.17% | 39.99% | 未测 |
| q235 | main | book | 8 | 1024/32 | 128 | 1 | aero / identity | -7.81% | 40.58% | 未测 |
| q235 | main | book | 8 | 1024/32 | 128 | 1 | eplb / static | -5.03% | 41.75% | 未测 |
| q235 | main | book | 8 | 1024/32 | 128 | 1 | eplb / identity | -9.58% | 40.33% | 未测 |
| q235 | main | book | 8 | 1024/32 | 128 | 1 | static / identity | -4.79% | 40.43% | 未测 |
| q235 | main | prover | 8 | 1024/32 | 128 | 1 | aero / eplb | +13.82% | 40.48% | 未测 |
| q235 | main | prover | 8 | 1024/32 | 128 | 1 | aero / static | +0.22% | 41.80% | 未测 |
| q235 | main | prover | 8 | 1024/32 | 128 | 1 | aero / identity | +1.71% | 41.28% | 未测 |
| q235 | main | prover | 8 | 1024/32 | 128 | 1 | eplb / static | -11.95% | 42.09% | 未测 |
| q235 | main | prover | 8 | 1024/32 | 128 | 1 | eplb / identity | -10.64% | 40.99% | 未测 |
| q235 | main | prover | 8 | 1024/32 | 128 | 1 | static / identity | +1.49% | 41.26% | 未测 |
| q235 | main | switch | 8 | 1024/32 | 128 | 1 | aero / eplb | +6.19% | 40.19% | 未测 |
| q235 | main | switch | 8 | 1024/32 | 128 | 1 | aero / static | -3.95% | 40.55% | 未测 |
| q235 | main | switch | 8 | 1024/32 | 128 | 1 | aero / identity | -8.50% | 40.04% | 未测 |
| q235 | main | switch | 8 | 1024/32 | 128 | 1 | eplb / static | -9.54% | 40.99% | 未测 |
| q235 | main | switch | 8 | 1024/32 | 128 | 1 | eplb / identity | -13.83% | 40.75% | 未测 |
| q235 | main | switch | 8 | 1024/32 | 128 | 1 | static / identity | -4.74% | 40.31% | 未测 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | aero / eplb | +5.59% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | aero / static | -8.32% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | aero / identity | -7.23% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | eplb / static | -13.18% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | eplb / identity | -12.15% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | static / identity | +1.19% | 100.00% | 0 |
| q235 | pilot | switch | 8 | 1024/1 | 128 | 1 | repeat / identity | +0.15% | 100.00% | 0 |
