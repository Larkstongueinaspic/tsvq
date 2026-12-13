# 教师复核索引

本次范围为代码、实验和复核记录。Codex 实现、运行并复算，Neon 仅评议交接文档与分工讨论，不接触代码和实测数据。A/B/C 沿用计划板块，尚无组员认领和独立复核。未制作讲稿，故没有讲稿页码。

| 问题 | 实验与证据 | 运行版本 | 对应入口 |
|---|---|---|---|
| 合成块与异常输入能否通过 | [S01 单机和 Spark](S01/README.md) | `780a438` | `scripts/run -m unittest discover -s tests -v` |
| A · 固定工作量增加核数的效果 | [A01 单机多核](A01/README.md) | `0f4de26` | `scale` |
| B · 同层一次更新的成本 | [B01 固定层对照](B01/README.md) | `0f4de26` | `micro` |
| C · 批大小、训练、画质、编码与压缩率 | [C01 图像实验](C01/README.md) | `0f4de26` | `micro` 和 `models` |
| 扩大码本和训练规模 | [C02 K=1024 与 STL-10](C02/README.md) | `8b3322f` | `large-k` 和 `stl` |
| 树搜索耗时及等价优化 | [C03 搜索诊断](C03/README.md) | `908ecd7` | `src.diagnostics cpu` |
| 单卡批量距离能加速多少 | [G01 CPU 与 GPU](G01/README.md) | `908ecd7` | `src.diagnostics gpu` |

## 扩展实验

新增实验的完整命令见上表各条目。数据、训练模型、码流和完整日志位于 `/data/yubo/tsvq/`，新增结果在 `runs/extended/`。先复现下方初版，再按 C02、C03 和 G01 运行。C02 可只用 CPU 独立完成。多机实验未开展。

再次核对 `agy models` 后，Neon high 仅据交接文档和分工讨论建议将 K、数据规模和单卡分开测试，并拆分索引复制及距离计算。为避免混入调度与数据传输时间，采纳分开对照的方案，额外测量传输成本。Codex 设计并实现了分界面编码器，独立执行实验、逐块复算并整理记录。版本 `908ecd7` 运行 `scripts/run -m unittest discover -s tests -v`，共 11 项通过，见 `runs/extension-tests.log`。仍有 PySpark socket 资源警告。

## 初版复现步骤

项目路径为 `/home/yubo/tsvq`。当前机器已配置 `.venv`，`data` 和 `runs` 分别链接到 `/data/yubo/tsvq/` 下的同名目录。原始事件日志、模型和码流仅保留在 `runs/0f4de26/`。新机器用 Python 3.11、Java 21 和下列命令准备环境，确保数据目录有足够空间。已配置的机器跳过前四条命令。

```bash
mkdir -p /data/yubo/tsvq/{data,runs}
ln -s /data/yubo/tsvq/data data && ln -s /data/yubo/tsvq/runs runs
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
bash scripts/cifar.sh
scripts/run -m unittest discover -s tests -v
scripts/bench review
scripts/run scripts/verify.py runs/review
```

基准从干净的 Git 工作区启动，每次使用新目录名以保留原始输出。实测命令为 `scripts/bench`，默认目录名为短提交号。只跑一项可执行 `scripts/run -m src.experiments micro --cores 4 --root runs/one`，按上表改为 `models` 或 `scale`。复算脚本需要完整六组输出，运行版本之后补入，训练和计时代码未改动。

## 初版实测环境和输入

- 单台 Intel Xeon Platinum 8358，128 个逻辑 CPU 可见，cgroup 未另设 CPU 和内存上限。Spark local[1/2/4/8] 分别指单机并发槽数，无 GPU。Python 3.11.17、NumPy 2.4.6、PySpark 3.5.7、Py4J 0.10.9.7、Java 21.0.13.1、Pillow 11.3.0。本机 venv 复用了已有 Python 环境中的 NumPy 和 Spark。运行器将 OpenBLAS、OMP、MKL 线程数均设为 1，JVM ActiveProcessorCount 为 8。
- [CIFAR-10 官方 binary](https://www.cs.toronto.edu/~kriz/cifar.html)，因单流较慢，实测使用同一文件的 HTTP 分段合并，整包 MD5 `c32a1d4ab5d03f1284b67883e8d87530` 与官网一致。下载脚本支持整包下载和校验。仅解出 `data_batch_1.bin` 和 `test_batch.bin`，复核时按文件内从 0 起的整图编号取连续前缀。标签不用，RGB 0–255，4×4 HWC 块，48 维，图像块以 float32 存储。每张图 64 块，未用测试图训练。初始平坦中心按种子 42 无放回采样，树沿最大方差维取均值 ± 半个标准差。
- 全部基准先预热一次，再连续测三次取中位数。各 JSON 的 `timing.*.trials` 保留每次墙钟秒数、输入块数、参与归约的 Python 进程数、作业、任务、Shuffle 字节。计时覆盖 Spark action 和广播，排除 JVM 启动、文件读取、初始缓存和准备平坦初始中心。Worker 数按归约时不同 PID 计，同一场实验可能轮用多个进程，不能当并发核数。作业与任务取自 Spark 事件日志。共享服务器负载可能影响计时，不以性能数值相等作为复现判据。
- 非 Spark 计时中 workers=1 表示本地进程。训练吞吐量按原始输入块数除以完整训练耗时，未乘轮数。SSE 统计使用 float64。真实图像对照要求分簇计数相等、向量和绝对差 ≤1e-10、每簇 SSE 比较容差 atol=1e-6、rtol=1e-12。

## 初版复算与审查记录

初次 `agy models` 提示未登录，故 S01 和基准代码由 Codex 独立完成。用户通知登录后重新查询，在空目录用 `gemini-4-neon-high`、high、plan 取得方案建议，仅提供交接与分工讨论。Neon 建议先做确定性单步对照，再做端到端检查，特别留意近常数相消、等距分支及惰性缓存。未将建议当作实验结果。

Codex 按此建议增加了包含 250 与 250.01 的近常数块、127 和 129 的等距中心以及 Spark 空分区检查。保留原计时方式，因为输入已物化、换层时先物化再释放旧缓存，且启动脚本限制了 BLAS 线程。初版未做扩展实验。

在干净版本 `7198786` 运行全部 7 项测试，并执行 `scripts/run scripts/verify.py runs/0f4de26`。全部通过，[核验输出](verified.txt) 中保留结果。脚本单独解析官方测试记录和 6 条码流，对每条的 65,536 个块逐坐标相减重新选择索引，复算全局 SSE、MSE、PSNR、长度和压缩倍数，另检查迭代计数、损失非增和计时中位数。完整日志为 `runs/final-tests.log` 和 `runs/final-verify.log`。Spark 测试仍有 socket 资源警告，未观察到任务失败。
