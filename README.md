# Spark-TSVQ：基于 Spark Core RDD 的手写分布式树结构向量量化

面向大规模 RGB 图像压缩场景，从零手写的平坦向量量化（Flat VQ）与平衡二叉树结构向量量化（Balanced TSVQ）实现。项目仅使用 **NumPy** 与 **PySpark Core RDD**（不调用 MLlib、scikit-learn、FAISS 等现成聚类或检索库），覆盖分块矩阵 RDD、同层批量建树、自包含二进制编解码以及垂直平分面等价树编码优化。

## 核心亮点

- **单机与 Spark 一致性**。合成数据上，`Local` 与 Spark 2、4 分区逐层中心最大绝对差为 0。15 项测试覆盖空分区、空簇、纯色退化、数值边界、缓存重算和换层失败恢复。
- **分块矩阵 RDD 与单机多核扩展**：用连续 `float32[B, 48]` 批次替代百万级独立 Python 对象，单轮提速 **`1.85×`**；在 524,288 块上 `local[8]` 相对单核提速 **`4.86×`**（约单线程 NumPy 耗时的 64%）。
- **同层批量建树**。固定第 4 层的一轮更新从逐节点的 8 个作业降到 1 个，提速 **8.10×**。原流程完整建树时，CIFAR-10 的 `K=1024` 用 69 个作业、27.28 秒，STL-10 的 `K=256` 用 55 个作业、21.21 秒。[B01](evidence/B01/README.md) · [C02](evidence/C02/README.md)
- **多档码本共享建树**。CIFAR-10 同时生成 `K=64、256、1024` 时，复用层前缀并合并换层统计，将作业数从 165 降至 60。单机 `local[4]` 同组实测从 36.98 秒降至 14.84 秒，三档码流与独立建树逐字节一致。[B02](evidence/B02/README.md)
- **垂直平分面等价树编码**：剖析并根治了“树搜索理论少算 5×–51× 却反而更慢 1.45×–3.06×”的内存搬运瓶颈（77.2% 非算术开销与 384 MiB 临时数组）；通过预计算平分面法向量与批内复用缓冲，`TreeEncoder` 较原树稳定提速 **`3.17×–3.64×`**，大码本 $K=1024$ 较全搜索提速 **`9.06×`**，21.3 万测试块逐块核对零误差。

---

## 核心效果展示

### 编码速度反超与原树耗时剖析（CIFAR-10，`B = 4096`，单线程 BLAS）

![CIFAR-10 搜索毫秒对比与 K=256 操作耗时分布](evidence/C03/search.png)

### 自然图像重建与误差对比（STL-10 `96×96`，`K = 256`，含码本实测压缩 **36.0×**）

![STL-10 K=256 重建与误差对比](evidence/C02/images-256.png)

> 各列依次为：原图、平坦 VQ、TSVQ 同叶全搜索、TSVQ 树贪心、同叶全搜索绝对误差 ×3、树贪心绝对误差 ×3。树贪心相对同叶全搜索 PSNR 仅降低约 `0.38 dB`，观感几乎无差异。

---

## 核心技术设计

1. **分块矩阵 RDD**。Worker 将 `4×4` RGB 图像块按 `B = 4096` 打包成连续矩阵。训练时 Driver 接收分区统计量，平坦 VQ 初始化时读取抽样图像，评测时读取测试图像。[分块与读取](src/codec.py) · [实验流程](src/experiments.py)
2. **同层批量建树与缓存管理**。沿父节点最大方差维二分，整层在一次扫描中同步更新。每层固定 5 轮时，默认作业数为 $7\log_2 K - 1$。`Spark(base, fuse_moments=True)` 用下一层的统计归约填充缓存，作业数降到 $6\log_2 K$。多个 K 可以通过 `train_prefixes` 共用一棵树。[建树](src/vq.py) · [缓存](src/spark.py)
3. **垂直平分面等价编码器**（[`src/search.py`](src/search.py)）：将每层左右子中心平方距离差化简为单次向量点积 $\Delta_i(x) = x^\top w_i - \theta_i$，建树后离线预计算（$K=256$ 仅 `0.187 ms`），在线原地复用单块 `scratch` 缓冲，并对落入极窄浮点误差带内的样本回退精确距离计算以保证零索引偏差。

完整公式推导、数据流与模块接口见 **[算法设计与系统架构](docs/architecture.md)**。

---

## 核心实验结果

### 1. Spark 分布式训练与扩展实测（单机 `local[p]`，单线程 BLAS）

| 实验项 | 数据与规模 | 基线 | 优化方案 | 实测提升 | 误差 |
|---|---|---:|---:|---:|---:|
| 分块矩阵对照（[C01](evidence/C01/README.md)） | 16,384 块，`K=64`，`local[4]` | `B=1`：0.296 s | `B=4096`：0.160 s | **1.85×** | 0 |
| 同层 vs 逐节点（[B01](evidence/B01/README.md)） | 第 4 层 8 父节点，16,384 块 | 8 作业：1.108 s | 1 作业：0.137 s | **8.10×** | 0 |
| 单机多核扩展（[A01](evidence/A01/README.md)） | 524,288 块，`K=256`，16 分区 | `local[1]`：2.907 s | `local[8]`：0.598 s | **4.86×**（效率 60.8%） | 0 |
| 三档码本建树（[B02](evidence/B02/README.md)） | 131,072 块，`K=64/256/1024`，`local[4]` | 分别训练 36.98 s | 共享前缀并合并换层 14.84 s | **2.49×** | 逐层中心差 0 |
| 百万块完整建树（[C02](evidence/C02/README.md)） | STL-10 1,179,648 块，`K=256` | — | `local[16]`，55 作业，21.21 s | — | — |

### 2. 编码性能、重建画质与含码本真实压缩率（`B = 4096`，单进程 CPU）

| 数据集 / K | 训练 (s) | 同叶全搜 (ms) | 原树 (ms) | 分界面 `TreeEncoder` (ms) | 较原树 / 较全搜 | 贪心 PSNR (dB) | 实际压缩倍数（含头与码本） |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 / 64 | 15.95 | 25.04 | 76.64 | **24.14** | 3.17× / 1.04× | 19.96 (−0.30) | **40.41×** |
| CIFAR-10 / 256 | 21.26 | 70.19 | 101.91 | **29.58** | 3.45× / 2.37× | 21.29 (−0.27) | **27.42×** |
| CIFAR-10 / 1024 | 27.28 | 335.59 | 129.45 | **37.03** | 3.50× / **9.06×** | 22.27 (−0.38) | 9.60×（`uint16`） |
| STL-10 / 256 | 21.21 | 170.55 | 261.78 | **71.90** | **3.64×** / 2.37× | 21.76 (−0.38) | **36.00×** |

> 单卡对照（[G01](evidence/G01/README.md)）：在 `B=4096` 下单张 A100 批量全搜索含 PCIe 传输较单线程 CPU 快 `6.51×–44.30×`，但在 `B=256, K=64` 下传输几乎抵消收益（`23.62 vs 24.83 ms`）。详见 **[实验设计与结果分析](docs/benchmarks.md)** 与 **[实验归档索引](evidence/README.md)**。

---

## 快速开始

### 安装依赖与运行单元测试

需要 Python 3.11+ 与 Java 17/21（PySpark 运行时）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 运行全部 15 项单元测试（无需下载外部数据集）
scripts/run -m unittest discover -s tests -v
```

### 最小代码调用示例

```python
import numpy as np
from src.codec import batches, cut, decode, encode, quality
from src.search import TreeEncoder
from src.vq import Local, train_tree

# 1. 在单机引擎上训练 6 层平衡 TSVQ（Spark 训练只需将 Local 替换为 src.spark.Spark）
images = np.random.default_rng(0).integers(0, 256, size=(64, 32, 32, 3), dtype=np.uint8)
blocks = cut(images)
levels, _ = train_tree(Local(batches(images, size=1024)), k=64, n=len(blocks), rounds=5)

# 2. 用预计算分界面编码器编码并封装为自包含 VQ01 码流
encoder = TreeEncoder(levels)
ids = encoder.encode(blocks)
stream = encode(ids, levels[-1], images.shape)

# 3. 解码还原并计算画质与真实压缩倍数
reconstructed, _ = decode(stream)
mse, psnr = quality(images, reconstructed)
print(f"PSNR={psnr:.2f} dB, ratio={images.nbytes / len(stream):.2f}x")
```

### 复现完整基准与码流核验

```bash
bash scripts/cifar.sh                 # 下载并校验 CIFAR-10
scripts/bench repro                   # 运行 micro / models / scale 基准
scripts/run scripts/verify.py runs/repro

# B02 三档码本的配对实验与独立复算
scripts/run -m src.experiments layers --cores 4 --root runs/repro-b02
scripts/run scripts/verify.py runs/repro-b02
```

完整环境配置、STL-10 扩展实验、搜索剖析与图表重绘命令见 **[环境配置与复现指南](docs/reproduction.md)**。

---

## 实验边界与已知局限

- **单机多核测试口径**：所有 Spark 并行结果均基于单机 `local[1..16]`，尚未在多节点集群上评测跨机网络与 Shuffle 扩展性。
- **训练与编码的成本权衡**：TSVQ 逐层训练总耗时高于固定 5 轮的平坦 VQ，优势体现在“一次离线建树、长期高频编码”的负载中。
- **小批小码本边界**：当 `B = 256` 且 `K = 64` 时，CPU 暴力全搜索（`26.48 ms`）仍略快于分界面树编码（`33.46 ms`），单卡 GPU 也会被 PCIe 传输抵消优势。

---

## 项目结构与文档导览

```text
.
├── src/                # 手写核心算法：VQ/TSVQ、Spark RDD、VQ01 编解码、分界面编码器与评测脚本
├── tests/              # 15 项单元与一致性测试（CPU / Spark / 换层缓存 / 前缀复用 / 编解码）
├── scripts/            # 统一运行包装脚本、CIFAR-10/STL-10 下载脚本、基准入口与独立码流复算器
├── figures/            # 依据归档 JSON 重绘搜索性能与剖面图的脚本
├── docs/               # 技术文档
│   ├── architecture.md # 算法设计与系统架构
│   ├── benchmarks.md   # 实验设计与结果分析
│   └── reproduction.md # 环境配置与复现指南
└── evidence/           # 8 组实验归档（原始 JSON、重建图、诊断图与独立复算日志）
```
