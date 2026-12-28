# M1-C · 只替换注意力后的残差加法

[Issue #4](https://github.com/YoctoHan/Nano-Transformers/issues/4) · [测量前预测](prediction.md) · [首测](records/measure.json) · [独立复测](records/repeat.json) · [分层采样](records/profile.json)

**本次 A800 实验中，标量 `cudalab.vector_add` 没有带来整模加速。** 两种序列长度下，独立加法的配对耗时中位数增加约 19%～21%，完整前向增加约 3.6%。长序列有 3 轮方向相反。保留 `torch.add` 为默认实现。

## 测量结果

每个长度用两个独立进程各测 10 轮，合并 20 轮，全部保留。前三列性能指标写作中位数 [最小值, 最大值]。加法为第一层真实输入的一次独立调用，整模从 GPU 上的 token IDs 到 logits。吞吐量逐轮按 `B × T × 1000 / 前向毫秒数` 换算，表示整段前向吞吐，不代表逐 token 解码速度。

| B × T | 实现 | 加法 μs | 整模 ms | tokens/s | 目标加法占 GPU kernel 时间比 | logits 最大绝对误差 |
|---|---|---:|---:|---:|---:|---:|
| 2 × 256 | torch | 7.420 [7.214, 10.882] | 0.8529 [0.8392, 1.0223] | 600303 [500817, 610139] | 1.217% | 0（参照） |
| 2 × 256 | cudalab | 8.843 [8.696, 12.936] | 0.8842 [0.8656, 0.9850] | 579031 [519777, 591463] | 1.287% | 0 |
| 2 × 32 | torch | 7.247 [7.086, 7.815] | 0.8608 [0.8500, 0.9105] | 74352 [70289, 75298] | 2.256% | 0（参照） |
| 2 × 32 | cudalab | 8.820 [8.657, 9.190] | 0.8934 [0.8777, 0.9626] | 71635 [66485, 72914] | 2.202% | 0 |

每轮先算 `100 × (cudalab 时间 / torch 时间 − 1)`，再取中位数。正值表示自写路径更慢。分别汇总两列后再相除会得到不同数值。

| T | 测量对象 | 首测中位差 | 复测中位差 | 合并中位差 [范围] | 自写更慢的轮数 |
|---:|---|---:|---:|---:|---:|
| 256 | 独立加法 | +18.39% | +21.09% | +19.40% [+10.79%, +33.08%] | 20/20 |
| 256 | 完整前向 | +4.29% | +3.08% | +3.57% [−14.15%, +9.96%] | 17/20 |
| 32 | 独立加法 | +20.36% | +21.62% | +21.03% [+17.59%, +23.60%] | 20/20 |
| 32 | 完整前向 | +3.74% | +3.55% | +3.59% [+1.99%, +6.19%] | 20/20 |

长序列的整模波动跨度大于中位差。按执行顺序拆分，torch 先测和 cudalab 先测时的长序列整模中位差分别为 +4.82% 和 +3.17%。短序列分别为 +3.55% 和 +3.62%。本机上短序列方向更一致，不能把 3.6% 当作换一台机器仍成立的固定代价。

## 哪一处发生了变化

同一个 [GPT 实例](../../nano_transformers/gpt.py) 在每次前向选好实现，传给两个 Block。每层只有下列第一行能切换。

```python
x = attention_add(x, self.attn(self.ln1(x)))
x = torch.add(x, self.mlp(self.ln2(x)))
```

默认 `attention_add` 是 `torch.add`。实验路径按需导入 [cudalab.vector_add](../../cudalab/ops.py)，调用已登记的 [标量 CUDA kernel](../../csrc/kernels/vector_add/vector_add.cu)。未改动注意力、MLP、嵌入、权重或 CUDA 源码。若处于训练模式、缺少推理模式、设备不合要求或扩展加载失败，实验路径报错。

**输入与正确性。** seed 0，默认两层、四头、C=128、FFN=512、词表 1024，FP32，`eval()` 和 `torch.inference_mode()`。每个进程只创建一份模型。先生成 [2, 256] 的 token IDs，T=32 取每行前 32 项。每一组共用同一份 GPU 输入。两种长度均在正式计时前通过校验。

- [校验代码](../../benchmarks/bench_residual.py) 在每次目标加法前检查两输入均在同一 CUDA 设备、同形状、同为 FP32 且连续。两组分别是 [2, 256, 128] 和 [2, 32, 128]。切换时没有额外的残差拷贝。短序列 token IDs 整理和搬运在计时区外完成。
- 用 `torch.testing.assert_close` 对比每层注意力残差输出、每个完整 Block 输出和最终 logits，`rtol=atol=1e-5`。两种长度下每个检查点的最大绝对误差均为 0。
- [计时](../../cudalab/bench.py) 使用同一 CUDA 流内的 Event，每组预热 10 次，连续 100 次取均值。每轮先测独立加法再测整模，两组均逐轮交替先后顺序。权重加载、输入生成、校验、临时 hook 和 profiler 均在计时区外。

## GPU 上实际执行了什么

[PyTorch Profiler](../../benchmarks/residual_profile.py) 在独立进程中对每种实现和长度分别预热 10 次，采样一次完整前向。只标记每层注意力后的加法，用 CPU 算子的 External id 或 CUDA 发射的 correlation 关联 GPU 事件，排除位置嵌入与 MLP 后的加法。分母是本次前向全部 GPU kernel 持续时间之和，不含 CPU 间隙及 memcpy。

| T | 路径 | 目标调用数 | 其中自写 kernel 次数 | 第 0 / 1 层 μs | 两层合计 / 全部 kernel μs |
|---:|---|---:|---:|---:|---:|
| 256 | torch | 2 | 0 | 2.144 / 2.144 | 4.288 / 352.413 |
| 256 | cudalab | 2 | 2 | 2.272 / 2.272 | 4.544 / 353.025 |
| 32 | torch | 2 | 0 | 2.080 / 2.048 | 4.128 / 183.013 |
| 32 | cudalab | 2 | 2 | 2.016 / 2.016 | 4.032 / 183.136 |

两层各有一次目标调用。对照组为 PyTorch 的向量化逐元素加法，实验组均为 `cudalab::vector_add_kernel<float>`。逐层完整名称见 [profile.json](records/profile.json)。仅用这次采样核实调用和占比，不把它当作正式计时。

## 为什么独立加法慢约两成，整模只慢几个百分点

1. **与 #2 交叉检查。** T=256 有 65,536 个元素。[#2](../m1a_vector_add_baseline/README.md) 的同规模 FP32 独立加法中位差为 +25.5%，本次为 +19.40%。方向一致，输入形状、数据来源和运行顺序不同。
2. **目标占比很小。** 预测两次目标加法占 GPU kernel 总时间低于 5%，采样结果为 1.2%～2.3%。T=256 的两次目标 kernel 合计仅多 0.256 μs，T=32 反而少 0.096 μs。单次采样不足以从这点差异判断内核快慢。预测中的 1.28% 是假设 GPU 时间也按 #2 的独立调用差距变化时的量级估算，不能用作完整前向的上限。
3. **两种时间的差别。** 配对的整模耗时差中位数分别为 +30.10 和 +30.61 μs，远大于独立加法差值中位数乘二（约 3 μs）。Eager 模式下，Event 之间可能有等待主机提交的空隙，自写路径还执行推理与设备检查、已缓存的模块导入和自定义算子分发。仅凭本实验无法把这约 30 μs 归因给某个环节。长序列另有 3 轮反向，保留全部样本。

## 环境与复现

2026-12-27，基于 [9c0ff77](https://github.com/YoctoHan/Nano-Transformers/tree/9c0ff77b8296a8ad221bfff39d32833f1f7ca437) 加本次改动。[文件校验值](measured.sha256) 对应服务器上实际验证的模型、CLI、计时、采样和测试代码。构建、测试和计时使用同一张 A800 80GB PCIe，驱动 580.159.04，CUDA Toolkit 12.9（nvcc 12.9.86），PyTorch 2.9.0+cu129，Python 3.12.12，GCC 11.4.0，pytest 9.2.0。release 构建，`-O3 -lineinfo`，目标 `sm_80`。

共享服务器使用已有的 `vllm/vllm-openai:v0.11.2` 离线容器，仅挂载选定的空闲卡。采样、首测、复测各自前后均见 14 MiB 已用显存、0% 利用率。该检查无法排除测量期间全部主机负载波动。使用镜像内 PyTorch 和编译器，pytest 及纯 Python 依赖通过只读使用的导入路径提供，未执行会下载其他版本的 `make env`。

以下在仓库根目录、已具备上述依赖的 CUDA 环境运行。若主机有多张 GPU，先用 `nvidia-smi` 确认可用卡，再通过 `CUDA_VISIBLE_DEVICES` 只暴露该卡。

```bash
git rev-parse HEAD
sha256sum -c experiments/m1c_attention_residual/measured.sha256
nvidia-smi
nvcc --version
python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2 make build PYTHON=python3
python3 -m pytest -q
python3 -m nano_transformers --device cuda --residual-add torch
python3 -m nano_transformers --device cuda --residual-add cudalab
python3 -m benchmarks.bench_residual profile
python3 -m benchmarks.bench_residual measure --rounds 10
python3 -m benchmarks.bench_residual measure --rounds 10 --output build/repeat
```

GPU 最终回归 84 通过、0 失败、0 跳过。Mac CPU 回归 51 通过、0 失败、33 项 CUDA 测试跳过。CLI 可加 `--seq-len 32` 做短序列检查，单独生成的短序列与上述截取前缀的计时输入有区别。

首测与采样输出在 `build/m1c/`，复测输出为 `build/repeat/measure.json`。归档时将复测文件改名为 `repeat.json`。四份原始 trace 保存在本地，未上传主机和进程信息。可在仓库根目录用下列代码复算合并结果。

```bash
python3 - <<'PY'
import json
from pathlib import Path
from benchmarks.bench_residual import summarize

root = Path("experiments/m1c_attention_residual/records")
first, repeat = [json.loads((root / f).read_text())["cases"] for f in ("measure.json", "repeat.json")]
for a, b in zip(first, repeat, strict=True):
    assert a["shape"] == b["shape"]
    print(a["shape"], summarize(a["rounds"] + b["rounds"]))
PY
```
