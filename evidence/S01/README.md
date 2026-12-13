# S01 · 合成块与边界检查

- 代码为 `780a438806a256654d35ffad8db7aa171e6f24da`，标签 `v0.2-correctness`。Codex 实现并执行，成员认领和独立复核待确认。Neon 未登录，未参与。
- 项目根目录运行 `scripts/run -m unittest discover -s tests -v`。Python 3.11.17、NumPy 2.4.6、PySpark 3.5.7、Java 21.0.13.1、单机 local[2]，BLAS 单线程。完整日志在 `runs/synthetic.log`，关键输出见 [checks.txt](checks.txt)。PySpark 运行有 socket ResourceWarning 和原生 Hadoop 库加载警告，6 项均通过。
- 输入为 NumPy default_rng(42) 生成的 4 张 32×32 RGB uint8 图，切出 256 块，聚合批长 100、100、56，4 分区时有空分区。K=4，平坦初始化种子 42，平坦和每层各固定 4 轮。历史 SSE 取每轮更新前的分配。
- A 检查独立逐坐标距离、更新均值、重复中心、空簇、每轮 256 块守恒。B 检查等距取左、退化、纯色与空分支。2 和 4 分区的首轮平坦、末轮平坦及各层最终中心相对单机最大绝对误差均为 0（限 1e-10）。各轮 SSE 最大绝对差分别为 7.45e-9、0（限 1e-6）。
- C 检查 RGB 顺序、矩形拼回、尾批、索引边界及损坏码流。同一组未取整叶子全搜索 SSE 63029159.9462，小于贪心的 63085442.9650。这里只验证性质，不据此推断自然图像质量。
