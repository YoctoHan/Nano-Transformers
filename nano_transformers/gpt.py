"""小型 GPT-3 风格参考模型：从 token IDs 到 logits 的单次前向。

结构沿用 GPT-2 / GPT-3 的 decoder-only、pre-LN 设计。默认只依赖 PyTorch。
CUDA 推理时可在同一份权重和输入上切换注意力后的残差加法。

与完整 GPT-3 的差异，均为有意简化：

- 规模：默认 2 层、4 头、隐藏维度 128、FFN 维度 512、上下文 256、词表 1024。
  GPT-3 175B 为 96 层、96 头、隐藏维度 12288、上下文 2048、BPE 词表 50257。
- 注意力：每层都是稠密因果自注意力，显式构造完整的 T×T 分数矩阵。
  GPT-3 交替使用稠密注意力和局部带状稀疏注意力。
- 只做单次前向：没有 tokenizer、预训练权重、dropout、KV 缓存和生成循环。
- 激活：使用精确的 GELU。GPT-2 的原始实现用的是 tanh 近似。
- 权重共享：LM head 与 token embedding 共用同一个矩阵，LM head 没有 bias，与 GPT-2 一致。
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class GPTConfig:
    """模型配置，默认值是示例规模。"""

    vocab_size: int = 1024
    max_seq_len: int = 256
    num_layers: int = 2
    num_heads: int = 4
    hidden_size: int = 128
    ffn_size: int = 512

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field.name} must be a positive integer, got {value!r}")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )

    @property
    def head_size(self) -> int:
        return self.hidden_size // self.num_heads


class CausalSelfAttention(nn.Module):
    """多头稠密因果自注意力。每个头计算 ``softmax(QKᵀ / √d_head + mask) V``。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_size = config.head_size
        # 一次线性变换同时得到 Q、K、V，输出的三段依次是 Q、K、V
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        # future_mask[i, j] 为 True 表示 j > i，即位置 i 不允许看到的未来位置。
        # 它不是权重，不写入 state_dict。
        future_mask = torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool)
        self.register_buffer("future_mask", future_mask.triu(diagonal=1), persistent=False)

    def _split_heads(self, x: Tensor) -> Tensor:
        """``[B, T, C]`` -> ``[B, H, T, D]``，第 h 个头取第 h 段连续的 D 个通道。"""
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.head_size).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, seq_len, hidden_size = x.shape
        q, k, v = self.qkv(x).split(hidden_size, dim=-1)
        q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)

        # 稠密分数矩阵 [B, H, T, T]：第 i 行是位置 i 对所有位置的打分
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)
        scores = scores.masked_fill(self.future_mask[:seq_len, :seq_len], float("-inf"))
        weights = scores.softmax(dim=-1)

        out = weights @ v  # [B, H, T, D]
        out = out.transpose(1, 2).reshape(batch_size, seq_len, hidden_size)
        return self.proj(out)


class MLP(nn.Module):
    """前馈网络：升维、GELU、降维。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.hidden_size, config.ffn_size)
        self.act = nn.GELU()
        self.proj = nn.Linear(config.ffn_size, config.hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.act(self.fc(x)))


class Block(nn.Module):
    """pre-LN Transformer block，两处残差相加都显式保留。"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.hidden_size)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.hidden_size)
        self.mlp = MLP(config)

    def forward(
        self, x: Tensor, *, attention_add: Callable[[Tensor, Tensor], Tensor] = torch.add
    ) -> Tensor:
        # 只有注意力后的残差加法参与对照，MLP 后始终使用 torch.add。
        x = attention_add(x, self.attn(self.ln1(x)))
        x = torch.add(x, self.mlp(self.ln2(x)))
        return x


class GPT(nn.Module):
    """token IDs ``[B, T]`` -> logits ``[B, T, vocab_size]``。

    权重在构造时随机初始化，取决于全局随机种子。想在不同设备上得到同一组权重，
    先在 CPU 上固定种子构造，再用 ``.to(device)`` 搬过去::

        torch.manual_seed(0)
        model = GPT(GPTConfig()).eval().to(device)
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.hidden_size)  # token embedding
        self.wpe = nn.Embedding(config.max_seq_len, config.hidden_size)  # 可学习的位置 embedding
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.num_layers))
        self.ln_f = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # 权重共享：两个模块指向同一个参数
        self.register_buffer("position_ids", torch.arange(config.max_seq_len), persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """GPT-2 风格的随机小权重：权重取 N(0, 0.02²)，bias 为 0，LayerNorm 保持默认的 1 和 0。"""
        for module in self.modules():
            if module is self.lm_head:
                continue  # 与 wte 共享权重，不重复初始化
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        # 写回残差流的两个投影按残差层数缩小，沿用 GPT-2 的做法
        residual_std = 0.02 / math.sqrt(2 * self.config.num_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=residual_std)

    def forward(self, token_ids: Tensor, *, residual_add: str = "torch") -> Tensor:
        """用 torch.add 或已有的标量 cudalab.vector_add 计算注意力后的残差。"""
        if token_ids.dim() != 2:
            raise ValueError(
                f"token_ids must have shape [batch, seq_len], got {tuple(token_ids.shape)}"
            )
        seq_len = token_ids.size(1)
        if not 1 <= seq_len <= self.config.max_seq_len:
            raise ValueError(
                f"seq_len must be in [1, max_seq_len={self.config.max_seq_len}], got {seq_len}"
            )

        # 每次前向仅选择一次实现。自定义算子无反向传播，不做隐式拷贝或回退。
        if residual_add == "torch":
            attention_add = torch.add
        elif residual_add == "cudalab":
            if self.training or not torch.is_inference_mode_enabled():
                raise RuntimeError("cudalab requires model.eval() and torch.inference_mode()")
            if not token_ids.is_cuda or self.wte.weight.device != token_ids.device:
                raise RuntimeError("cudalab requires model and token IDs on the same CUDA device")
            from cudalab import vector_add

            attention_add = vector_add
        else:
            raise ValueError(f"residual_add must be 'torch' or 'cudalab', got {residual_add!r}")

        # 位置 embedding 是 [T, C]，对 batch 维广播
        x = self.wte(token_ids) + self.wpe(self.position_ids[:seq_len])
        for block in self.blocks:
            x = block(x, attention_add=attention_add)
        return self.lm_head(self.ln_f(x))
