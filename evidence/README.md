# 实验归档索引（Benchmark Evidence）

本目录归档全部 7 组实验的原始指标 JSON、可视化重建图、搜索诊断图与独立码流复算日志。整体结果解读与局限讨论见 [`docs/benchmarks.md`](../docs/benchmarks.md)，通用环境搭建与重跑步骤见 [`docs/reproduction.md`](../docs/reproduction.md)。

| 编号 | 实验目标 | 详细说明与数据 | 对应版本 | 对应入口 |
|---|---|---|---|---|
| **S01** | 合成块、数值一致性与边界验证 | [S01 单机与 Spark 对照](S01/README.md) · [checks.txt](S01/checks.txt) | `4d0a1dd` (`v0.2-correctness`) | `scripts/run -m unittest discover -s tests -v` |
| **A01** | 固定工作量的单机多核扩展（`local[1..8]`） | [A01 多核扩展](A01/README.md) · [JSON](A01/scale-8.json) | `d63bf1f` | `src.experiments scale` |
| **B01** | 固定树层：同层批量 vs 逐节点一轮更新 | [B01 同层对照](B01/README.md) · [micro.json](B01/micro.json) | `d63bf1f` | `src.experiments micro` |
| **C01** | 分块批大小、CIFAR-10 训练画质与真实字节 | [C01 CIFAR-10 实验](C01/README.md) · [models.json](C01/models.json) | `d63bf1f` | `src.experiments micro` / `models` |
| **C02** | 扩大码本（`K=1024`）与 STL-10 百万块建树 | [C02 扩展实验](C02/README.md) · [verified.txt](C02/verified.txt) | `da9ece9` | `src.experiments large-k` / `stl` |
| **C03** | 原树编码瓶颈剖析与垂直平分面等价优化 | [C03 搜索诊断](C03/README.md) · [cpu.json](C03/cpu.json) | `9fe1b4d` | `src.diagnostics cpu` |
| **G01** | 单线程 CPU vs 单卡 A100 批量全搜索对照 | [G01 单卡对照](G01/README.md) · [gpu.json](G01/gpu.json) | `9fe1b4d` | `src.diagnostics gpu` |

## 实测基准环境与统计约定

- **硬件与软件**：单台 Intel Xeon Platinum 8358（128 逻辑核，单机 `local[1..16]` 并发），Python 3.11.17、NumPy 2.4.6、PySpark 3.5.7、Py4J 0.10.9.7、Java 21.0.13.1、Pillow 11.3.0。单卡对照使用 1 张空闲 NVIDIA A100-SXM4-40GB（CUDA 13.0，PyTorch 2.14.1+cu130）。
- **单线程 BLAS 限制**：所有 CPU 与 Spark 基准通过 `scripts/run` 将 `OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS`、`OMP_NUM_THREADS` 固定为 `1`，JVM `ActiveProcessorCount` 设为 `8`。
- **数据集与划分**：
  - [CIFAR-10 官方二进制版](https://www.cs.toronto.edu/~kriz/cifar.html)（MD5 `c32a1d4ab5d03f1284b67883e8d87530`）：使用 `data_batch_1.bin` 与 `test_batch.bin` 连续前缀整图划分，训练与测试严格分离。
  - [STL-10 官方二进制版](https://cs.stanford.edu/~acoates/stl10/)：使用 `unlabeled_X.bin` 与 `test_X.bin`（列优先 RGB 通道），整包及解包文件均经 MD5 校验。
  - 图像块按 `4×4` HWC 展平为 48 维 `float32` 向量，平坦初始化种子 `42`，树沿最大方差维取均值 ± 半个标准差。
- **计时与误差容差**：全部基准预热 1 次后连续实测 3 次（`C03`/`G01` 实测 5 次并轮换顺序）取中位数；计时覆盖 Spark action 与广播，排除 JVM 启动、读盘与初始缓存；作业、任务与 Shuffle 指标取自 Spark 事件日志。真实图像对照要求分簇计数相等、中心最大绝对差 `≤ 1e-10`、每簇 SSE 比较容差 `atol=1e-6, rtol=1e-12`。

## 独立码流复算结果

- 基础套件（`C01` 共 6 条码流）逐块复算日志：[verified.txt](verified.txt)
- 扩展套件（`C02` 共 6 条码流）逐块复算日志：[C02/verified.txt](C02/verified.txt)

复算脚本 [`scripts/verify.py`](../scripts/verify.py) 独立读取官方测试集与输出码流，逐坐标相减重选索引并验证全局 SSE、MSE、PSNR、码流字节长度、压缩倍数、每轮计数守恒、损失非增与“同叶全搜索 SSE ≤ 树贪心 SSE”。全部 11 项单元测试与 12 条码流均已验证通过。
