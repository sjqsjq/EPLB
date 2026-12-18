# 基准输入与结果

| 目录 | 内容 |
|---|---|
| [bookcorpus_grid](bookcorpus_grid/) | 三种输入长度的 BookCorpus 提示文本，保留每组的 short 输出版本 |
| [final_grid](final_grid/) | 五种输入长度的请求，保留每组的 O1 版本 |
| [comprehensive_grid](comprehensive_grid/) | 各长度的 O1 请求、独立样本集以及特殊的 512 条 L4096_O256 请求 |
| [multidomain](multidomain/) | 多域输入 |
| [results](results/) | 历史实测结果 |

## 恢复其他输出长度

35 个 JSONL 与保留文件共用完全相同的提示文本。仓库保存每组的基础文件和原始版本的 [SHA-256 清单](grid_sha256.json)。[恢复脚本](../scripts/restore_grid.py)只调整请求 ID、输出上限和 EOS 设置。每个文件在写入原路径前须通过哈希校验。

八卡 vLLM 客户端及旧版网格测试客户端会在请求计时前按需恢复缺失的标准输入。自定义数据文件保持原样。直接读取 JSONL 的外部程序可以先从仓库根目录执行以下命令。

```bash
# 只恢复指定文件
python3 OEPLB/scripts/restore_grid.py OEPLB/benchmarks/bookcorpus_grid/medium_long.jsonl

# 恢复并校验全部 35 个版本，约占 416 MiB
python3 OEPLB/scripts/restore_grid.py --all
```

恢复只使用 Python 标准库和本地数据。重复执行会校验已存在的目标文件。若内容与历史校验值不同，脚本会报告冲突并保留现有文件。生成的文件已加入 Git 忽略列表。

BookCorpus 的 medium 和 long 分别对应 256 和 1,024 个输出 token 上限，允许 EOS。两个数字网格的 O64、O256 和 O1024 使用固定输出长度。comprehensive_grid 中 L4096_O1024 与 L4096_O256 共用 512 条输入，其他长度组合按各自的基础文件还原。
