# Qwen 单 token 机制与静态布局复核

这些命令用于复现 LOCAL-013 和 LOCAL-014。需要旧版已通过 strict 的运行环境、q235-prefill-01 的私有 pilot 与三个正式块、相同的模型和源码，以及真实的 AERO_ROOT 和 END_UTC。在另一次分配复现时应先在该分配准备同名的全新已验收参考会话，不改写本轮截止时间或已有目录。切换实验前先按 AGENTS.md 同步留言。每次仅启动一个 GPU 服务。

## 图表

只需要已上传的脱敏表格及 Matplotlib，即可在仓库根目录生成 PDF 或将扩展名改为 png。

```bash
python3 B300/plot_prefill_repeats.py --results B300/results/q235-prefill-01 --out ../q235-prefill-3blocks.pdf
python3 B300/plot_qwen_mechanisms.py ../q235-mechanisms.pdf
python3 B300/plot_qwen_static.py ../q235-static.pdf
```

主图是在各块中分别除以配对 Identity 吞吐，再取三个百分比的中位数。补充实验仅运行一次，展示绝对吞吐及与既有各方法三个块的吞吐中位数相比的变化。不同日期或时段的单次差异无法独立证明机制的因果效应。既有静态 EPLB 的画像独立性仍待确认。

## 冻结请求和验收

```bash
source "$AERO_ROOT/env.sh"
export B300_STAGING_MIB=4096
unset AERO_VERIFY_MIGRATION_BYTES
python3 B300/qwen_extra.py --root "$AERO_ROOT" --until "$END_UTC" \
  --method fixed16 --scenario switch --session q235-fixed16-01
```

先检查完整的参考 pilot、模型、软件版本和实际加载的 SGLang。使用参考会话的输入文件和校验值，核验输出数量、单请求长度和各基线的输出摘要。将 fixed16 和对应会话名改为 half，得到第二个实验。Fixed-16 保留原搜索、每窗 300 步上限、至少 8 对、预填充采集与异步搬运，按 16 个前向固定设定规划机会。half 使用完整自适应控制，只将 300 改为 150。程序会保留失败，禁止在原目录覆盖重试。

## 独立画像和同窗 CPU 复核

```bash
cal=q235-calibration-01
d="$AERO_ROOT/private/$cal"
python3 B300/qwen_calibration.py --root "$AERO_ROOT" --until "$END_UTC" --session "$cal"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 B300/qwen_window_compare.py "$d"
python3 B300/qwen_static.py "$d" datafore
python3 B300/qwen_static.py "$d" moetuner
```

标定用前述参考会话提交的非测试源码，模型、路由和填充来自真实的服务。标定与正式实验跨域。文件包含私有信息，留在运行目录。回放前先复核 94 层、原始和对齐计数、映射、原算法的搜索步数、候选检查次数及模拟结果。只用闭合窗口。固定单核可在以上 CPU 命令前加 taskset 并指定本机可用 CPU。ILP 使用 SciPy 1.16.3 的 HiGHS，0.2% 目标相对间隙，逐层限 3 秒。限时可行解受运行环境影响，逐轮复现应使用已冻结的私有映射并核对 SHA-256。没有整数可行解时停止。

## 新静态对照

```bash
method=datafore
scenario=switch
session="q235-$method-$scenario-01"
python3 B300/qwen_extra.py --root "$AERO_ROOT" --until "$END_UTC" \
  --method "$method" --scenario "$scenario" --session "$session" --calibration "$cal"
```

两方法在同一独立 Prefill 画像上逐层分组，每层 128 个逻辑专家，每卡 16 个，各专家恰好一次。datafore 按负载从大到小为未满且总负载最低的卡分配专家。moetuner 是最小化每层最大簇负载的 min-max ILP 变体，未实现以各簇绝对偏差之和为目标的方案。两者均按簇中最小专家编号重新排序，簇内升序，未优化拓扑。切换到 prover 和 book 时保持布局。只在临时运行时副本的权重加载结束后，检查主机与设备映射和禁用动态迁移的状态。计时路径沿用旧版后端。既有动态和静态 EPLB 各额外使用 16 个副本，解读时需注明容量差异。

各新增计时组完成后，指定该组的实际 session 运行以下检查。只上传汇总、配置说明和留言。

```bash
python3 B300/qwen_extra_report.py "$AERO_ROOT/private/$session" "B300/results/$session"
```
