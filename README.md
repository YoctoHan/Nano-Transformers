# cudalab

系统学习 CUDA 编程的练习仓库。Python 负责搭模型、写测试和 benchmark；C++ 通过 libtorch 接收张量并做参数检查；CUDA kernel 负责真正的计算。

```
Python    cudalab.vector_add(a, b)                 模型 / 测试 / benchmark
   │
   ▼
PyTorch   torch.ops.cudalab.vector_add             dispatcher 按张量所在设备分发
   │
   ▼
C++       vector_add_cuda(const at::Tensor&, ...)  检查输入、分配输出、按 dtype 分派、发射 kernel
   │
   ▼
CUDA      vector_add_kernel<<<grid, block>>>       在 GPU 上执行
```

## 目录结构

```
.
├── csrc/                         C++ / CUDA 源码，编译为 cudalab/_C.so
│   ├── registration.cpp          所有算子的 schema 声明 + Python 模块入口
│   ├── common.cuh                公共宏与工具函数（输入检查、ceil_div）
│   └── kernels/
│       └── vector_add/
│           └── vector_add.cu     kernel + host 函数 + CUDA 实现注册
├── cudalab/                      Python 包
│   ├── __init__.py               加载 _C.so 并导出算子
│   ├── ops.py                    算子的 Python 封装
│   └── bench.py                  基于 CUDA event 的计时工具
├── nano_transformers/            默认纯 PyTorch，CUDA 推理可选自写残差加法
│   ├── gpt.py                    小型 GPT-3 风格模型：token IDs -> logits
│   └── __main__.py               前向示例
├── tests/                        正确性测试（与 PyTorch 原生实现对比）
├── benchmarks/                   性能测试脚本
├── scripts/setup_env.sh          一键搭建 / 恢复环境
├── setup.py                      扩展编译配置（torch.utils.cpp_extension）
├── pyproject.toml
└── Makefile
```

## 快速开始

```bash
make env                      # 首次或容器重建后执行：安装 Python 3.12 + torch 2.11 (cu128) 并编译扩展
source .venv/bin/activate
make test
python benchmarks/bench_vector_add.py
```

修改 `csrc/` 下的代码后执行 `make build`（ninja 增量编译，只重编改动过的文件），Python 侧的修改无需重新编译。

这台机器的 GPU 是共享的，跑 benchmark 前先用 `nvidia-smi` 看一下占用，再通过 `CUDA_VISIBLE_DEVICES=<空闲卡号>` 指定 GPU，否则测出来的数据会有噪声。

## 参考模型

`nano_transformers/gpt.py` 是一个小型 GPT-3 风格模型，只做从 token IDs 到 logits 的单次前向，权重随机初始化。后续每替换一个算子，都用相同的权重和输入回到它做对照。它只依赖 PyTorch，不需要 GPU，也不需要编译扩展，装好 `torch` 和 `pytest` 就能在仓库根目录运行：

```bash
python -m nano_transformers              # [2, 256] 的 token IDs -> [2, 256, 1024] 的 logits
python -m pytest -q tests/test_gpt.py    # 形状与边界、因果性、注意力公式、整模接线
```

没有安装 NumPy 时，PyTorch 会打印一条 `Failed to initialize NumPy` 的警告，不影响结果。

默认配置是 2 层、4 个头、隐藏维度 128、FFN 维度 512、词表 1024、最大序列长度 256，可以通过 `GPTConfig` 调整。每个 block 是 pre-LN 结构，`x = x + attention(ln1(x))` 和 `x = x + mlp(ln2(x))` 两处残差相加默认都用 `torch.add`。

和完整的 GPT-3 相比，这里做了几处简化：

- **规模缩小。** GPT-3 175B 是 96 层、96 个头、隐藏维度 12288、上下文 2048、BPE 词表 50257。
- **全稠密注意力。** 每层都显式构造完整的 T×T 分数矩阵。GPT-3 交替使用稠密注意力和局部带状稀疏注意力。
- **只做单次前向。** 没有 tokenizer、预训练权重、dropout、KV 缓存和生成循环。
- **精确 GELU。** GPT-2 的原始实现用的是 tanh 近似。
- **权重共享。** LM head 与 token embedding 共用同一个矩阵，LM head 没有 bias，与 GPT-2 一致。

没有 GPU 时，`python -m pytest` 会跳过带 `cuda` 标记的用例。GPU 环境运行全套测试前请先编译扩展。

## 注意力后的残差加法

`model(token_ids, residual_add="cudalab")` 只切换注意力后的加法，MLP 后仍用 `torch.add`。自写实现要求 CUDA、`eval()` 和 `torch.inference_mode()`。扩展不可用时会报错。默认 `residual_add="torch"` 无需导入扩展。

```bash
python -m nano_transformers --device cuda --residual-add torch
python -m nano_transformers --device cuda --residual-add cudalab
python -m benchmarks.bench_residual measure
python -m benchmarks.bench_residual profile
```

计时与采样分开运行，结果写到 `build/m1c/`。两种模式都先检查两层残差、Block 输出和 logits。详见 [#4 实验记录与复现步骤](experiments/m1c_attention_residual/README.md)。

## 新增一个算子

以 `relu` 为例：

1. 新建 `csrc/kernels/relu/relu.cu`，写 kernel 和 host 函数 `relu_cuda`，文件末尾注册实现：
   ```cpp
   TORCH_LIBRARY_IMPL(cudalab, CUDA, m) { m.impl("relu", &relu_cuda); }
   ```
2. 在 `csrc/registration.cpp` 中声明 schema：`m.def("relu(Tensor x) -> Tensor");`
3. 在 `cudalab/ops.py` 中加 Python 封装，并在 `cudalab/__init__.py` 中导出。
4. 新建 `tests/test_relu.py`，与 `torch.relu` 对比结果。文件开头照 `tests/test_vector_add.py` 加上 `pytestmark = pytest.mark.cuda`，并把 `import cudalab` 放在 CUDA 可用的判断里，这样没有 GPU 的机器会跳过这些用例。
5. `make build && make test`

`setup.py` 会自动收集 `csrc/` 下所有 `.cpp` / `.cu`，不需要修改。

## 调试与性能分析

- 越界访问 / 数据竞争检查：`compute-sanitizer python -m pytest tests/test_vector_add.py -x`
- 单步调试 kernel：`make debug`（以 `-G` 编译），然后 `cuda-gdb --args python your_script.py`；调试完执行 `make build` 即可恢复优化版本（编译参数变化后 ninja 会自动重编）
- Nsight Compute 分析 kernel：`ncu -k regex:vector_add -c 1 python benchmarks/bench_vector_add.py`，加 `--set full -o report` 可导出报告到宿主机上用 GUI 查看。release 编译带了 `-lineinfo`，报告里可以对应到源码行
  - 注意：宿主机上运行着 `dcgm-exporter`，它占用 GPU 性能计数器，会导致 ncu 报 `driver resource was unavailable`。需要在宿主机上暂停它的 profiling 采集（或临时停掉该服务）后才能使用 ncu

## 学习路线

- [x] 01 vector_add：thread / block / grid、全局索引、边界检查
- [ ] 02 访存优化：合并访存、向量化读写（float4）、grid-stride loop
- [ ] 03 reduction：shared memory、bank conflict、warp shuffle
- [ ] 04 softmax / layernorm：按行归约、kernel 融合、online softmax
- [ ] 05 GEMM：naive → shared memory tiling → register tiling → Tensor Core
- [ ] 06 autograd：为自定义算子注册反向传播，用它们在 Python 中搭一个小模型
- [ ] 07 进阶：FlashAttention 等
