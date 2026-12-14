# 算法设计与系统架构

本项目不依赖 MLlib、scikit-learn 或 FAISS，完全基于 NumPy 与 PySpark Core RDD 手写实现了平坦向量量化（Flat VQ）、平衡二叉树结构向量量化（Balanced TSVQ）、同层批量分布式训练以及垂直平分面树编码器，并以 RGB 图像压缩作为端到端评测场景。

---

## 1. 图像分块与自包含二进制码流

### 1.1 4×4 RGB 分块表示

输入的 RGB 图像（形状 `[N, H, W, 3]`，像素值域 `0–255`，要求 `H` 与 `W` 为 4 的倍数）按从上到下、从左到右切分为不重叠的 `4×4×3` 图像块，按 HWC 顺序展平为 48 维连续 `float32` 向量（见 [`src/codec.py`](../src/codec.py) 中的 `cut` / `join`）：

- 单个未压缩 `4×4` RGB 图像块占用 **48 字节**。
- 当码本大小 `K ≤ 256` 时，每个块仅需 1 字节 `uint8` 索引；当 `256 < K ≤ 65536` 时，使用 2 字节小端 `uint16` 索引。
- 分块与拼回严格互逆；每批数据保留原图编号 `image` 与块序号 `position`，以支持尾批及无损还原校验。

### 1.2 `VQ01` 二进制码流格式

为了按**真实字节**而非忽略码本的理论值衡量压缩率，编码器输出自包含、字节对齐的二进制码流（[`encode`](../src/codec.py) / [`decode`](../src/codec.py)）：

| 区域 | 字节长度 | 编码格式与说明 |
|---|---:|---|
| 文件头 `HEADER` | 16 B | 小端 `<4sIHHI`：魔数 `b"VQ01"`、图像张数 `N`、高 `H`、宽 `W`、码本大小 `K` |
| 共享解码码本 | `K × 48 × 4` B | 小端 `float32`，共 `K` 个 48 维叶子代表块 |
| 叶子索引流 | `N × (H/4) × (W/4) × s` B | `K ≤ 256` 时 `s = 1`（`uint8`），否则 `s = 2`（`<u2`），不做位打包 |

解码端仅需查表 `centers[ids]`，将像素裁剪至 `[0, 255]` 后四舍五入（`np.rint`）为 `uint8` 并拼回图像；树内部节点仅用于编码端路由，不写入解码码流。

---

## 2. 分块矩阵 RDD（Block-Matrix RDD）

在 PySpark 中直接把数百万个 48 维图像块存成数百万条独立 Python 对象，会引发两个严重开销：
1. JVM 与 Python Worker 之间产生海量序列化/反序列化开销；
2. 分区内只能退化为逐条 Python 循环计算距离，无法调用底层 BLAS。

因此本项目在 [`src/vq.py`](../src/vq.py) 定义连续批次数据结构 `Batch`，并在 [`src/codec.py`](../src/codec.py) 的 `image_rdd` 中按批构建 RDD：

```python
@dataclass
class Batch:
    x: np.ndarray        # float32[B, 48]，连续内存块矩阵
    image: np.ndarray    # int32[B]，所属图像编号
    position: np.ndarray # int32[B]，图内块位置序号
    node: np.ndarray     # int32[B]，当前 TSVQ 树层对应的节点编号
```

**设计取舍**：
- 默认批大小 `B = 4096`（支持不足 `B` 的尾批），将 RDD 记录数压低数千倍，批内距离直接走连续矩阵乘法。
- **批大小 `B` 与 RDD 分区数完全解耦**：内存受限时只需调小 `B`，无需触发昂贵的 `repartition`。
- 建树时 Worker 按文件区间读取训练图像，Driver 接收分区统计量。平坦模型初始化时 Driver 读取抽样块所在的图像，编码评测使用单机读取的测试集。
- 批内对齐维护 `node` 字段，为后续 TSVQ 同层批量训练提供零额外 Join 的路由索引。

---

## 3. 手写平坦 VQ 与 Spark 通用分区聚合

### 3.1 距离计算与数值稳健性

平坦 VQ 的最近中心查找（[`nearest`](../src/vq.py)）采用展开式批量矩阵乘法，并在 `float64` 下计算：

$$
\|x - c\|_2^2 = \|x\|_2^2 + \|c\|_2^2 - 2\,x c^\top
$$

- 对浮点舍入导致的微小负值原地截断为 `0`；距离相等时 `argmin` 确定性地选择较小编号。
- 单元测试另实现逐坐标直接相减的参考距离函数做交叉验证，覆盖近常数相消（如 `250` 与 `250.01`）和严格等距平局场景。

### 3.2 `broadcast + mapPartitions + treeReduce` 归约骨架

平坦 VQ、TSVQ 层方差统计、TSVQ 同层节点分裂三种运算共用同一套增量统计量 `Stats` 与分区聚合内核（[`partition`](../src/vq.py) + [`Spark.aggregate`](../src/spark.py)）：

```text
Driver 广播中心矩阵 centers (K×48, K=256 时 < 100 KB)
  │
  ▼  mapPartitions (每个分区仅产 1 条 float64 Stats；空分区返回零值)
Worker 分区内批量计算 nearest / children / moments，累加 sums, counts, sse [, squares]
  │
  ▼  treeReduce(Stats.add) (多级树形合并，流量仅与 K 有关，与样本数 N 无关)
Driver 按 counts 更新中心均值（空簇保留上一轮中心），随后销毁 broadcast
```

- **单机与 Spark 共享同一执行内核**：`Local`（单机）与 `Spark`（分布式）实现相同的 `aggregate` / `advance` 接口，外层 `lloyd` 与 `train_tree` 代码完全一致，便于在相同初始中心下逐轮核对零误差。
- **空分区与空簇保护**：即使分区为空（如 256 块、批长 100、4 分区时存在空分区），`partition` 仍产出全零 `Stats` 避免 `treeReduce` 报错；更新均值时对 `counts == 0` 的空簇保留上一轮旧中心，确保中心始终有限且样本计数严格守恒。

---

## 4. 平衡二叉树 TSVQ 与同层批量训练

对于码本大小 $K = 2^L$，平衡 TSVQ 是一棵深度为 $L = \log_2 K$ 的满二叉树。第 $\ell$ 层（$\ell = 1, \dots, L$）包含 $2^{\ell-1}$ 个父节点与 $2^\ell$ 个子节点，父节点 $i$ 的左右子节点编号固定为 $2i$ 与 $2i+1$，末层编号即为叶子码字索引。

### 4.1 确定性最大方差二分初始化

每次分裂前，先通过 `aggregate(parents, mode="moments")` 一次扫描统计各父节点内样本的均值 $\mu_i$ 与二阶矩，得到逐维方差 $\sigma_i^2$，在 [`bisect`](../src/vq.py) 中沿方差最大的维度 $d^* = \arg\max_d \sigma_{i,d}^2$ 生成一对对称初始子中心：

$$
c_{2i} = \mu_i - 0.5\,\sigma_{i,d^*} e_{d^*}, \qquad c_{2i+1} = \mu_i + 0.5\,\sigma_{i,d^*} e_{d^*}
$$

- **无随机选点依赖**：给定训练集和树深，建树过程完全确定可复现。
- **退化分支兜底**：当某父节点全为纯色块或样本为空（$\sigma_{i,d^*} = 0$）时，直接复制父中心并记录退化节点编号，保证满二叉树结构不断枝。

### 4.2 同层批量训练：将每轮作业数从 $O(K)$ 压至 $O(1)$

若按递归思路在 Spark 中为每个父节点单独 `filter` 并提交一次作业，第 $\ell$ 层包含 $2^{\ell-1}$ 个父节点；当 $K=1024$（$L=10$）、每层迭代 5 轮时，全树作业数将按 $O(K)$ 爆炸至数千个，调度开销远大于计算本身。

本项目改为**同层批量推进**（[`train_tree`](../src/vq.py)）：

1. **一轮一作业**：批内已携带当前层 `node` 编号，Driver 将整层 $2^\ell$ 个子中心一次性广播；`mapPartitions` 在 `mode="split"` 下扫描一遍数据，每个样本仅与自身父节点对应的左右两个子中心比距，再经一次 `treeReduce` 同步更新整层所有子节点。
2. **换层冻结推进**：本层迭代结束后，调用 `advance(parents)` 将全量数据的 `node` 映射到下一层。
3. **默认作业数**。固定每层 5 轮更新，另做 1 次矩统计，每个非末层再用 1 次独立计数作业物化新层。总作业数为

$$
N_{\text{jobs}}(K) = 7\log_2 K - 1
$$

当 $K$ 从 64 增至 1024（扩大 16 倍）时，实际 Spark 作业数仅从 **41** 温和增至 **69**。

### 4.3 Spark 缓存与广播生命周期控制

`Spark.advance` 用训练完成的子中心路由每个块。新 RDD 的 `persist` 只标记缓存策略，后续 action 负责实际计算。两条执行路径都在 action 成功后切换到新层并释放旧中间层，基础 RDD 由调用方管理。[缓存实现](../src/spark.py)

| 换层方式 | 新层的首次 action | 下一层的统计量 | 每层 5 轮、深度 L 时的作业数 |
|---|---|---|---:|
| `Spark(base)` | `count` | 额外调用一次 `treeReduce` | 7L − 1 |
| `Spark(base, fuse_moments=True)` | `treeReduce` | 直接使用首次归约结果 | 6L |

归约对每个分区都产生一条统计记录，空分区返回零统计量。归约结束时，所有分区都已执行过路由。若作业失败，释放候选 RDD 和本次广播，从旧层重试。成功的路由广播一直保留到上下文退出，淘汰分区可以沿依赖链重新计算。[回归测试](../tests/test_layers.py)

### 4.4 同时训练多档码本

训练时，`K` 只决定终止深度。相同根节点下，第 1 层的统计量和分裂结果相同。若第 i 层的路由与中心相同，下一层看到的样本与初始中心也相同。沿此递推，较浅的树正好是最深树的前缀。复用要求训练数据、分区与聚合顺序、初始化、轮数及收敛条件一致。

```python
from src.spark import Spark
from src.vq import train_prefixes

with Spark(base, fuse_moments=True) as engine:
    models = train_prefixes(engine, [64, 256, 1024], n=131072, rounds=5)
levels, history = models[256]
```

示例中的 `base` 为包含 131,072 个块的已缓存 RDD。各档结果复用中心数组和逐层训练记录，按只读方式使用，独立修改时先复制。单独生成一档时，可直接对启用融合的引擎调用 `train_tree`。[B02 实验](../evidence/B02/README.md)

---

## 5. 编码瓶颈与垂直平分面等价优化

### 5.1 为什么理论少算几十倍，原始树搜索反而更慢？

按距离计算次数看，当 $K=256$ 时全搜索每块需算 256 次距离，深度 8 的树搜索仅需 $2 \times 8 = 16$ 次（少算 16 倍）。但分段实测表明，在 $K=64$ 与 $K=256$ 下原始树编码反而比同叶全搜索慢 **1.45×–3.06×**（详见 [`docs/benchmarks.md`](benchmarks.md)）。

根因在于**内存访问模式差异**：
- **全搜索**：一次大型 `x @ c.T` 矩阵乘法吃满 CPU 缓存与 BLAS 流水线。
- **原始树搜索**（[`children`](../src/vq.py)）：每层按样本编号拷贝两份 `B × 48` 中心数组、转为 `float64`、分配两份 `B × 48` 差值临时数组再平方求和。在 CIFAR-10（65,536 块、8 层）上仅差值临时数组累计规模就达 **384 MiB**，取中心、类型转换与逐项相减三项占核心循环耗时的 **77.2%**。

### 5.2 垂直平分面等价化简与近边界护栏

对父节点 $i$ 的左右子中心 $l_i, r_i \in \mathbb{R}^{48}$，将两项平方欧氏距离作差：

$$
\begin{aligned}
\Delta_i(x) &= \|x - l_i\|_2^2 - \|x - r_i\|_2^2 \\
            &= \bigl(\|x\|_2^2 - 2x^\top l_i + \|l_i\|_2^2\bigr) - \bigl(\|x\|_2^2 - 2x^\top r_i + \|r_i\|_2^2\bigr) \\
            &= 2\,x^\top(r_i - l_i) - (r_i - l_i)^\top(r_i + l_i) \\
            &= x^\top w_i - \theta_i
\end{aligned}
$$

其中法向量 $w_i = 2(r_i - l_i)$ 与标量阈值 $\theta_i = (r_i - l_i)^\top(r_i + l_i)$ **仅依赖冻结后的树中心**，与待编码图像块无关。当 $\Delta_i(x) > 0$ 时右子中心更近，否则选左子中心（与原实现严格等距取左保持一致）。

[`TreeEncoder`](../src/search.py) 的工程落地包含三点：
1. **离线一次预计算**：树冻结后预先算好每层的 $(w, \theta)$；$K=256$ 时构造耗时仅 **0.187 ms**，额外内存约 296 KB。
2. **在线单缓冲原地复用**：每批申请一块与 `x` 等大的 `scratch` 缓冲，通过 `np.take(w, ids, axis=0, out=scratch, mode="clip")` 原地取一份法向量，取数减半且零差值数组分配，再用 `np.einsum("ij,ij->i", x, scratch) - threshold[ids]` 一步判定分支。
3. **浮点舍入护栏回退**：展开式与直接相减存在不同的浮点舍入顺序，对落入 $|\text{score}| \le \text{guard}$ 极窄边界带内的样本回退调用参考函数 `children`，确保在所有测试集、所有批长下输出索引与原贪心实现 **100% 逐块一致**。

该优化仅替换编码期搜索内核，Spark 训练流程与 `VQ01` 解码码流格式保持零改动。

---

## 6. 核心模块一览

| 模块文件 | 职责说明 |
|---|---|
| [`src/vq.py`](../src/vq.py) | `Batch`、`Stats`、平坦 `nearest`、树路由 `children` / `greedy` / `route`、`bisect`、`lloyd`、`train_tree` 与单机引擎 `Local` |
| [`src/spark.py`](../src/spark.py) | PySpark 上下文封装 `context`、物化辅助 `materialize` 与分布式引擎 `Spark`（`aggregate` / `advance` 及资源清理） |
| [`src/codec.py`](../src/codec.py) | 4×4 RGB 分块/拼回、CIFAR-10 与 STL-10 二进制读取、`image_rdd`、`VQ01` 编解码及 MSE/PSNR 计算 |
| [`src/search.py`](../src/search.py) | 垂直平分面预计算与原地复用缓冲编码器 `TreeEncoder` |
| [`src/device.py`](../src/device.py) | 基于空闲卡检查的单卡 PyTorch 批量全搜索对照实现（非 GPU 实验不导入 PyTorch） |
| [`src/experiments.py`](../src/experiments.py) | `micro`（分块/同层对照）、`models`（CIFAR-10 完整模型）、`scale`（单机多核扩展）、`large-k` 与 `stl` 实验入口 |
| [`src/diagnostics.py`](../src/diagnostics.py) | 搜索方法消融计时、原树内核分段剖析以及 CPU vs 单卡 GPU 批量距离对照 |
| [`src/measure.py`](../src/measure.py) | Spark 事件日志解析，提取作业数、任务数、Shuffle 读写字节及聚合进程统计 |
| [`scripts/verify.py`](../scripts/verify.py) | 独立码流复算器：直接解析官方原始图像与输出码流，逐坐标重算验证索引、SSE、PSNR 与码流字节长度 |
