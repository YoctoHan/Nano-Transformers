# M1-D · FP32 每个线程读写四个数，何时更快？

[Issue #5](https://github.com/YoctoHan/Nano-Transformers/issues/5) · [测量前预测](prediction.md) · [首测](measure.json) · [复测](repeat.json) · [实际调用](trace.json) · [访存指令](loads.txt) · [实测源码校验值](measured.sha256)

**在这张 A800 上，2²⁴ 和 2²⁸ 个元素时，float4 相对标量版连续 12 轮都更快。** 配对加速比分别为 1.0135× 和 1.0153×。其余三组没有稳定优势。五组都没有稳定跑赢 `torch.add`。

## 结果

两次独立进程各 6 轮，合并全部 12 轮。每格是单次调用的中位数 [最小值, 最大值]，单位 μs。每轮用同一对 GPU 输入，轮换三种实现的全部六种执行顺序。每次预热 10 次，CUDA Event 连续计时 100 次取均值。先对照 `torch.add` 做零容限验证，生成输入、校验和采样均在正式计时外。独立调用包括正常的输出分配和发射过程，Event 区间可能包含 GPU 等待主机提交的空隙。

| N | 标量 | float4 | torch.add |
|---:|---:|---:|---:|
| 65,536 | 8.981 [8.916, 9.394] | 9.079 [9.009, 9.357] | 7.523 [7.381, 7.810] |
| 1,048,576 | 9.099 [9.008, 9.186] | 9.073 [8.977, 9.175] | 7.496 [7.332, 7.619] |
| 16,777,216 | 122.978 [122.946, 123.039] | 121.351 [121.184, 121.648] | 121.005 [120.866, 121.276] |
| 268,435,456 | 1906.210 [1906.102, 1906.394] | 1877.589 [1870.556, 1879.032] | 1876.183 [1873.947, 1876.813] |
| 1,048,579 | 9.139 [9.044, 9.556] | 9.129 [9.033, 9.337] | 7.624 [7.479, 7.766] |

有效带宽按 `12 × N / 耗时中位数(ms) / 10⁶` 计算，表示逻辑读写量。加速比先在同轮计算 `标量时间 / float4 时间` 再汇总，大于 1 表示向量版更快。两列中位数相除与配对比值中位数可能不同。

| N | 标量 GB/s | float4 GB/s | torch.add GB/s | 加速比中位数 [范围] | float4 胜标量 |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 87.6 | 86.6 | 104.5 | 0.9889 [0.9618, 1.0255] | 3/12 |
| 1,048,576 | 1383.0 | 1386.9 | 1678.7 | 1.0033 [0.9874, 1.0126] | 7/12 |
| 16,777,216 | 1637.1 | 1659.0 | 1663.8 | 1.0135 [1.0110, 1.0145] | 12/12 |
| 268,435,456 | 1689.9 | 1715.6 | 1716.9 | 1.0153 [1.0144, 1.0191] | 12/12 |
| 1,048,579 | 1376.8 | 1378.4 | 1650.3 | 0.9990 [0.9919, 1.0352] | 5/12 |

## 实现和证据

- [Python 入口](../../cudalab/ops.py) `cudalab.vector_add_float4(a, b)` 经 [torch.ops 注册](../../csrc/registration.cpp) 调用 [同一套 C++ 校验与分配逻辑](../../csrc/kernels/vector_add/vector_add.cu)。原有 `cudalab.vector_add` 继续运行标量 kernel。两者均为每块 256 个线程、同卡同流、分配新输出。没有对齐拷贝、grid-stride 循环或块大小调优。
- FP32 的三个实际首地址须全部 16 字节对齐。令 `q = N // 4`，线程 i 处理第 i 个完整四元组，最前面的 `N % 4` 个线程各额外计算下标 `4q + i`。例如 N=1031 有 257 组，需要两块，线程 0～2 还各补一个尾元素。N=1～3 时仅执行尾部，N=0 不发射。
- [单独采样](../../benchmarks/trace_vector_add.py)显示对齐 FP32、2²⁰+3、两输入都偏移 4 个 FP32 时各发射一次向量 kernel。仅 a 或仅 b 偏移 1 个 FP32 时分别得到余数 (4,0,0) 和 (0,4,0)，均发射一次标量 kernel。FP16、BF16、FP64 同样回退，空张量没有 CUDA 事件。
- [sm_80 反汇编](loads.txt)显示向量主体有两条 LDG.E.128 和一条 STG.E.128，尾部使用标量指令。预测中的“四分之一”指处理相同数量的四元组时，跨活跃线程累计的主体访存指令量。单个线程依然是两读一写。两路输入加一路输出仍要逻辑读写 12N 字节。这里没有测 DRAM 事务或缓存命中率。
- 结果与预测的大方向一致。最大规模的 1.0153× 与 [#2 的标量基线](../m1a_vector_add_baseline/README.md) 相对 PyTorch 约 1.5% 的差距在同一量级。小规模时块数减少或提交开销可能抵消收益。尾部组在两次进程中的中位比为 0.9951 和 1.0064，无法据此断定尾部有固定惩罚。下一轮只改变每块线程数，优先检查 N=65,536 的并行度。

## 环境与复现

2026-12-28，基于 [9c0ff77](https://github.com/YoctoHan/Nano-Transformers/tree/9c0ff77b8296a8ad221bfff39d32833f1f7ca437) 加本次更改。单张 NVIDIA A800 80GB PCIe，驱动 580.159.04，CUDA Toolkit 12.9（nvcc 12.9.86），PyTorch 2.9.0+cu129，Python 3.12.12，GCC 11.4.0，pytest 9.2.0，Compute Sanitizer 2025.2.1。release 构建，sm_80，-O3 -lineinfo。seed 0，FP32，一维连续输入。两次计时前后 GPU 均为 14 MiB、0% 利用率。共享主机仍可能存在 CPU 波动。

在仓库根目录先用 nvidia-smi 选空闲卡，只向进程暴露该卡。首次运行 make env，原生代码变更后执行 make build 和 make test。普通联网环境可按仓库默认的 cu128 配置搭建。下面展示本次 cu129 版本对应的命令。

```bash
nvidia-smi
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2
export TORCH_VERSION=2.9.0 TORCH_INDEX_URL=https://download.pytorch.org/whl/cu129
make env
make build && make test
sha256sum -c experiments/m1d_float4/measured.sha256
compute-sanitizer --tool memcheck --error-exitcode 42 .venv/bin/python -m pytest tests/test_vector_add.py -x
mkdir -p build/m1d
.venv/bin/python -m benchmarks.trace_vector_add > build/m1d/trace.json
cuobjdump --dump-sass cudalab/_C*.so | c++filt | awk '/Function : /{keep=($0 ~ /vector_add_float4_kernel|vector_add_kernel<float>/)} keep && /Function : |LDG|STG/{print}'
.venv/bin/python -m benchmarks.bench_vector_add --float4 --rounds 6 --output build/m1d/measure.json
.venv/bin/python -m benchmarks.bench_vector_add --float4 --rounds 6 --output build/m1d/repeat.json
```

本次用已有的 vllm/vllm-openai:v0.11.2 离线容器，和仓库默认的 PyTorch 2.11.0 / cu128 有区别。首次 make env 在离线解析 PyTorch 时失败。重新用 uv venv --system-site-packages 复用容器已有包，把系统包的 dist-info 元数据复制到隔离环境让 uv 识别，用 UV_OFFLINE=1 和 UV_FIND_LINKS 指向预备的 pytest 及纯 Python 依赖 wheel 后，原版 make env 自检通过。没有修改仓库的安装脚本。

最终 [GPU 测试](../../tests/test_vector_add.py) 全套 90 通过，memcheck 下 50 个向量加法用例全部通过，ERROR SUMMARY 为 0 errors。只挂载了一张 GPU，未运行需要两块卡的检查分支。用于计时的源码与最后回归版本一致，最后只在测试中补充了 N=1031。原有不带参数的 benchmark 保留。
