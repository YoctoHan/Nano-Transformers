# M1-A · vector_add 基线

关联 [#2](https://github.com/YoctoHan/Nano-Transformers/issues/2)。在不改 kernel 和计时脚本的前提下，测出 `cudalab.vector_add` 与 `torch.add` 在哪些输入规模上差距最大、且多轮方向一致。

## 预测（写于测量之前）

**大数组更可能拉开差距，FP16 比 FP32 更明显。**

- 大数组（`2^24`、`2^28`）的耗时由访存决定。`cudalab.vector_add` 每个线程只处理 1 个元素，FP16 时一次读写只有 2 字节。按我对 PyTorch 逐元素 kernel 的了解，`torch.add` 每个线程处理多个元素并做向量化读写，同样的数据量需要的线程数和访存指令更少。这一点测量前没有在本机核实，属于假设。预计 cudalab 更慢：FP32 慢 10%～30%，FP16 慢 1 倍以上。
- 小数组（`2^16`）两种实现都被固定开销主导，包括 dispatcher 分发、输出分配和 kernel 发射，kernel 本身的差别被掩盖。差异主要来自调用路径，预计相对差在 ±30% 以内，方向可能随主机负载变化。
- `2^20` 处于两种状态的过渡区，不做单独预测。

## 测量方案

沿用 Issue 给出的命令，基线为 [6df53c2](https://github.com/YoctoHan/Nano-Transformers/tree/6df53c2)，release 构建，单张空闲 A800。

- FP32、FP16 各测 `N = 2^16, 2^20, 2^24, 2^28`，由 `benchmarks/bench_vector_add.py` 原样执行。
- 计时用 `cudalab/bench.py` 的 CUDA Event，每组预热 10 次、计时 100 次取均值。
- 跑三轮，每轮是一个独立进程。汇总中位数和最小值至最大值。
- 相对差按 `(t_cudalab / t_torch - 1) × 100%` 逐轮计算，正值表示自写实现更慢。
- 有效带宽按 `3 × N × 元素字节数 / 耗时(ms) / 10^6` 计算，单位 GB/s，代表两读一写的逻辑工作量。

结果待测。
