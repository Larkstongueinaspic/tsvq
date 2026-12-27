# 环境配置与复现指南

本指南介绍 Linux 环境准备、单元测试、8 组实验与独立码流复算。所有路径均以仓库根目录为基准。

---

## 1. 环境准备

### 基础依赖

- **Python**：3.11+（实测版本 3.11.17）
- **Java**：OpenJDK 17 或 21（PySpark 运行时依赖，实测版本 21.0.13.1）
- **Python 包**：见 [`requirements.txt`](../requirements.txt)（`numpy`、`pyspark`、`py4j`、`pillow`）
- **可选依赖**：
  - `G01` 单卡对照需带 CUDA 的 PyTorch 与可用 NVIDIA GPU（通过 `nvidia-smi` 检查空闲卡；其余全部实验无需 GPU 且不导入 PyTorch）。
  - 重绘 [`figures/gen_fig_search.py`](../figures/gen_fig_search.py) 仅需安装 `matplotlib`（使用内置 `STIXGeneral` 字体，无需额外安装中文字体）。

### 创建虚拟环境

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

或使用 `uv`：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

仓库内的包装脚本 [`scripts/run`](../scripts/run) 会自动：
- 将 `OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS`、`OMP_NUM_THREADS` 固定为 `1`，防止多 Worker 线程争抢；
- 绑定 `SPARK_LOCAL_IP=127.0.0.1`，并将临时目录指向 `runs/tmp`；
- 固定 JVM `ActiveProcessorCount=8` 并使用 `.venv/bin/python` 执行目标模块。

---

## 2. 运行单元测试（S01，无需下载数据集）

```bash
scripts/run -m unittest discover -s tests -v
```

共 15 项测试。

- [`tests/test_layers.py`](../tests/test_layers.py) 验证多个 K 的前缀、提前收敛、缓存淘汰后重算和失败重试。
- [`tests/test_cpu.py`](../tests/test_cpu.py)：逐坐标距离校验、平坦/树训练、空簇、退化纯色块、近常数与等距平局、码流损坏拦截；
- [`tests/test_spark.py`](../tests/test_spark.py)：单机 `Local` 与 Spark 2/4 分区（含空分区）逐轮零误差对比；
- [`tests/test_extended.py`](../tests/test_extended.py)：STL-10 列序读取、尾批、`uint16` 大码本编解码；
- [`tests/test_search.py`](../tests/test_search.py)：`TreeEncoder` 与参考实现 `greedy` 的逐块一致性及边界护栏回退验证。

> PySpark 本地模式退出时可能出现标准库的 socket `ResourceWarning` 或原生 Hadoop 库提示，属于正常现象，不影响断言结果。

---

## 3. 下载与校验数据集

所有数据默认存放在仓库根目录下的 `data/`（已在 `.gitignore` 中忽略；若磁盘空间有限，可将 `data/` 和 `runs/` 软链到大容量数据盘）：

```bash
# 下载并 MD5 校验 CIFAR-10 官方二进制包（约 170 MB）
bash scripts/cifar.sh

# 下载并 MD5 校验 STL-10 官方二进制包（解包需预留 6 GiB 以上空间）
bash scripts/stl.sh
```

- `scripts/cifar.sh` 校验整包 MD5 `c32a1d4ab5d03f1284b67883e8d87530`，解出 `data_batch_1.bin` 与 `test_batch.bin`。
- `scripts/stl.sh` 分段并发拉取并校验整包及 `unlabeled_X.bin`、`test_X.bin` 的官方 MD5。

---

## 4. 复现全部基准实验

### 4.1 CIFAR-10 核心套件（A01 / B01 / C01）

一键运行分块对照、同层对照、CIFAR-10 `K=64/256` 完整模型及 `local[1/2/4/8]` 多核扩展，结果写入 `runs/repro/`：

```bash
scripts/bench repro
```

也可按单项独立执行：

```bash
scripts/run -m src.experiments micro  --cores 4 --root runs/repro
scripts/run -m src.experiments models --cores 4 --root runs/repro
scripts/run -m src.experiments scale  --cores 8 --root runs/repro
```

### 4.2 大码本与 STL-10 扩展实验（C02）

```bash
scripts/run -m src.experiments large-k --cores 4 --root runs/repro-ext
PYSPARK_SUBMIT_ARGS='--driver-memory 5g pyspark-shell' \
  scripts/run -m src.experiments stl --cores 16 --root runs/repro-ext
```

### 4.3 树搜索消融剖析与单卡对照（C03 / G01）

复用上述步骤训练保存的冻结模型与测试码流，分别运行 CPU 消融剖析与单卡 A100 对照：

```bash
# CPU 编码器消融与原树内核分段剖析（B = 256 / 1024 / 4096）
scripts/run -m src.diagnostics cpu \
  --base runs/repro --extra runs/repro-ext --out runs/repro-ext/cpu.json

# 单卡 GPU 批量全搜索对照（要求存在空闲 NVIDIA GPU 及 CUDA PyTorch）
scripts/run -m src.diagnostics gpu \
  --base runs/repro --extra runs/repro-ext --out runs/repro-ext/gpu.json
```

---

### 4.4 多档码本建树与换层缓存（B02）

下载 CIFAR-10 后可独立运行。`layers` 使用同一份缓存依次测试分别建树、共享层前缀、共享层前缀并合并换层统计。三档码本的训练计时与逐块验证见 [B02](../evidence/B02/README.md)。

```bash
scripts/run -m src.experiments layers --cores 4 --root runs/repro-b02
scripts/run scripts/verify.py runs/repro-b02
```

## 5. 独立逐块码流复算

[`scripts/verify.py`](../scripts/verify.py) 不依赖训练代码，直接解析官方原始二进制测试集与输出的 `VQ01` 码流，对每个测试块逐坐标相减重新匹配最近中心，独立校验全局 SSE、MSE、PSNR、码流字节数、压缩倍数、每轮计数守恒、损失非增以及“同叶全搜索 SSE ≤ 树贪心 SSE”：

```bash
scripts/run scripts/verify.py runs/repro
scripts/run scripts/verify.py runs/repro-ext
```

---

## 6. 重绘搜索诊断图表

[`figures/gen_fig_search.py`](../figures/gen_fig_search.py) 直接读取归档的 `evidence/C03/cpu.json`，使用 Matplotlib 内置 `STIXGeneral` 字体重新生成 `evidence/C03/search.png` 与 `evidence/C03/search.pdf`：

```bash
python figures/gen_fig_search.py
```
