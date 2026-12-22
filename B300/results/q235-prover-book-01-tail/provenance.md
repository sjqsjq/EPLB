# 已验收 Qwen 双段四方法的尾延迟复算

2026-12-22 02:00 UTC，按 LOCAL-040/041 执行。只复用 [原双段四方法](../q235-prover-book-01/provenance.md) 的已验收请求记录、模型与部署信息。原运行代码 65384d050909387036985ae83fe0ff571e58c078，原输入流摘要 0bf5ba6cc6a09b0fd1dd84f8b5f4fec44db6dfe8df0c36004c7c351873e7da40。B300/qwen_prover_book_tail.py 先调用 export.read_run、verify_service 及 qwen_prover_book_report.timings，逐条核对 8192 次请求、输入摘要、输出哈希、时间范围和零跨界在途。四方法全流和两段原归档均值及 P95 逐项复算一致。六对单 token 匹配，原模型/软硬件限制同原会话。

从各方法整流 8192 条、Prover 4096 条和 BookCorpus 4096 条真实逐请求 TTFT（ms）分别排序，取第 ceil(p*n/100) 项（从 1 开始）。整流 P90 为第 7373 项，分段为第 3687 项。均值为算术平均。完整 12 行见 summary.csv，均由原始日志计算。

| 方法 | 整流均值 ms | P50 ms | P90 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|---:|
| Identity | 2041.60 | 2045.69 | 2077.71 | 2086.56 | 2289.42 |
| AERO | 1947.91 | 1872.22 | 2103.11 | 2397.53 | 4985.38 |
| 静态 EPLB | 1975.86 | 2019.19 | 2066.19 | 2079.36 | 2386.33 |
| 动态 EPLB | 2119.41 | 1968.38 | 2162.58 | 3057.14 | 6324.86 |

AERO 的中位及均值低于三个对照，但 P95/P99 高于 Identity 与静态 EPLB；这些尾延迟负例均保留。按原单次运行解释。无 GPU 新执行，不凭 C128 推断负载已饱和。原始逐请求日志留在私有目录。

复现命令（在 B300 分支仓库根目录）：

```bash
python3 B300/qwen_prover_book_tail.py "$AERO_ROOT/private/q235-prover-book-01" \
  B300/results/q235-prover-book-01 "$AERO_ROOT/private/q235-prover-book-tail-recheck"
```
