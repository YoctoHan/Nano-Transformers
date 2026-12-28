# Inference Delta

**在固定硬件、模型和请求工况下，替换 vLLM 实际调用的一处算子，能让整批请求快多少？**

[路线图](ROADMAP.md) · [首例配置](cases/opt-1.3b-a100-b8-s512-g128/case.json) · [校验实现](inference_delta/case.py) · [M1 复现指南](docs/m1.md)

## 首例 · OPT-1.3B

| 基线 | 工况 | 进度 |
| --- | --- | --- |
| 原版 vLLM 0.36.0 · 单张 A100-SXM4-40GB · FP16 · TP=1 | 8 条请求一次提交，每条输入 512、输出 128 tokens，greedy，关闭前缀缓存 | 已定义工况，尚未加载模型、选定算子或计时 |

[OPT-1.3B](https://huggingface.co/facebook/opt-1.3b) 是 GPT-3 同类的公开权重参照。使用前请核对 [Meta 模型许可](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/MODEL_LICENSE.md)，本案例仅用于非商业研究。

## 在本地校验

从仓库根目录运行。Python 3.10+，只用标准库，不需要安装 PyTorch、vLLM 或 CUDA。校验不下载权重，也不启动推理。

```bash
python3 -m inference_delta cases/opt-1.3b-a100-b8-s512-g128/case.json
python3 -m unittest discover -s case_tests
```

也可以执行 `make check-case`。默认安装 `python -m pip install .` 只提供 Python 模块。示例 JSON 随仓库和源码包提供。安装 wheel 后从任意目录向 CLI 传入本地案例文件即可。

有效案例返回 `planned`，单条长度预算 640 tokens，每批输出 1024 tokens。这些是从输入计算出的预算。缺字段、重复键、版本冲突、上下文越界或混用计时边界均报错并退出。离线检查无法证明模型在指定镜像中可运行。

## 如何读数据

1. **冷启动**　从新进程启动到首批全部返回，另记录引擎就绪、提交和首 token 的时刻。
2. **稳态**　复用已预热的引擎，主指标为同一批从提交到全部返回的墙钟时间。预热轮数待原版自比后确定。
3. **单点替换**　先确认原版调用路径和融合边界，再选择一个候选。把额外拷贝、类型转换、分派和回退都计入。算子耗时与整批耗时分别报告。

## 历史基线 · M1

M1 在自建小模型和 PyTorch 上验证测量方法，保留原始导入名、路径及校验和。它的 A800 结果只适用于原实验。

| 问题 | 证据 |
| --- | --- |
| CUDA 向量加法相比 `torch.add` 慢在哪里？ | [M1-A · 输入规模与精度](experiments/m1a_vector_add_baseline/README.md) |
| 如何让两层参考模型只切换一个调用？ | [M1-B · 模型](nano_transformers/gpt.py) · [测试](tests/test_gpt.py) |
| 只换注意力后的残差加法有收益吗？ | [M1-C · 测到前向耗时增加约 3.6%](experiments/m1c_attention_residual/README.md) |
| 单线程读写四个数何时有效？ | [M1-D · float4 与标量路径](experiments/m1d_float4/README.md) |

旧版 `make env` 会安装 M1 的 PyTorch 和 CUDA 扩展。请在单独的 M1 环境中使用，保持 vLLM 基线环境不变。
