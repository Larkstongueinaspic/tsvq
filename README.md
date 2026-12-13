# 基于 Spark RDD 的分布式树结构向量量化算法设计与优化

以大规模图像压缩为例。A100_new 工作目录为 `/home/yubo/tsvq`。已完成手写 CPU 与 PySpark RDD 实现、CIFAR-10 与 STL-10 子集实验及单卡距离对照。复现命令和实测结果见[复核索引](evidence/README.md)。

| 读者 | 入口 |
|---|---|
| 小组讨论、分配汇报 | [三人分工及验收标准](docs/三人分工.md) |
| 算法实现、数据与实验 | [原始交接文档](docs/TSVQ_项目交接.md) |
| 教师复核、提交与版本 | [版本与复核](docs/版本与复核.md) |

## 代码与验证

- [数值内核与树训练](src/vq.py) · [Spark 归约](src/spark.py) · [图像与码流](src/codec.py)
- [实验入口](src/experiments.py) · [测试](tests/) · [输出复算](scripts/verify.py)
- [合成数据](evidence/S01/README.md) · [多核扩展](evidence/A01/README.md) · [同层更新](evidence/B01/README.md) · [搜索与重建](evidence/C01/README.md)
- [K=1024 和 STL-10](evidence/C02/README.md) · [树搜索耗时与优化](evidence/C03/README.md) · [单卡距离对照](evidence/G01/README.md)

已配置环境可直接运行 `scripts/run -m unittest discover -s tests -v`。本机已有实验可用 `scripts/run scripts/verify.py runs/0f4de26` 复算。组会稿记录计划分工，实际贡献由组员确认。
