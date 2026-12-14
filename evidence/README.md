# 实验归档索引（Benchmark Evidence）

本目录归档 8 组实验。各组说明列出输入、计时边界与复算方法。[结果分析](../docs/benchmarks.md) · [环境与复现](../docs/reproduction.md)

| 编号 | 实验目标 | 详细说明与数据 | 当前仓库的实现提交 | 对应入口 |
|---|---|---|---|---|
| **S01** | 合成块、数值一致性与边界验证 | [S01 单机与 Spark 对照](S01/README.md) · [checks.txt](S01/checks.txt) | `4d0a1dd` (`v0.2-correctness`) | `scripts/run -m unittest discover -s tests -v` |
| **A01** | 固定工作量的单机多核扩展（`local[1..8]`） | [A01 多核扩展](A01/README.md) · [JSON](A01/scale-8.json) | `d63bf1f` | `src.experiments scale` |
| **B01** | 固定树层：同层批量 vs 逐节点一轮更新 | [B01 同层对照](B01/README.md) · [micro.json](B01/micro.json) | `d63bf1f` | `src.experiments micro` |
| **B02** | 同时生成三档码本，分步验证前缀复用与换层统计 | [B02 完整建树](B02/README.md) · [layers.json](B02/layers.json) | `15fadb2` | `src.experiments layers` |
| **C01** | 分块批大小、CIFAR-10 训练画质与真实字节 | [C01 CIFAR-10 实验](C01/README.md) · [models.json](C01/models.json) | `d63bf1f` | `src.experiments micro` / `models` |
| **C02** | 扩大码本（`K=1024`）与 STL-10 百万块建树 | [C02 扩展实验](C02/README.md) · [verified.txt](C02/verified.txt) | `da9ece9` | `src.experiments large-k` / `stl` |
| **C03** | 原树编码瓶颈剖析与垂直平分面等价优化 | [C03 搜索诊断](C03/README.md) · [cpu.json](C03/cpu.json) | `9fe1b4d` | `src.diagnostics cpu` |
| **G01** | 单线程 CPU vs 单卡 A100 批量全搜索对照 | [G01 单卡对照](G01/README.md) · [gpu.json](G01/gpu.json) | `9fe1b4d` | `src.diagnostics gpu` |

原始 JSON 中记录的运行提交分别为 A01、B01、C01 的 `0f4de26`，C02 的 `8b3322f`，C03、G01 的 `908ecd7`。这些编号来自早期运行环境，上表列出当前仓库中各功能的实现提交。B02 的运行提交与表中编号一致。

## 实测基准环境与统计约定

B02 在 Ryzen 7 7745HX、Python 3.12.3、Java 17、Spark `local[4]` 上轮换计时，采用同机独立建树作为基线。以下硬件和版本适用于其余历史实验。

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
- B02 三档码流的逐块复算与中心对照见 [B02 核验说明](B02/README.md)。当前测试集含 15 项测试，新增用例覆盖前缀复用、缓存重算和失败恢复。

复算脚本 [`scripts/verify.py`](../scripts/verify.py) 独立读取官方测试集与输出码流，逐坐标相减重选索引并验证全局 SSE、MSE、PSNR、码流字节长度和压缩倍数。
