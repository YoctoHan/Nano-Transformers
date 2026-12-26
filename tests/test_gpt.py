"""小型 GPT 参考模型的测试。只依赖 PyTorch 和 pytest，不加载编译扩展 ``cudalab._C``。

在仓库根目录执行::

    python -m pytest -q tests/test_gpt.py
"""

import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from nano_transformers import GPT, GPTConfig
from nano_transformers.gpt import CausalSelfAttention

SEED = 0
# 同一个量换一种形状、写法或设备来算，浮点舍入顺序不同，按这组容限比较
RTOL, ATOL = 1e-5, 1e-5
# 注意力对照里的权重被放大过，输出量级在 10 左右，绝对容限按这个量级放宽
ATTENTION_ATOL = 1e-4


def make_model(config: GPTConfig | None = None, seed: int = SEED) -> GPT:
    torch.manual_seed(seed)
    return GPT(config or GPTConfig()).eval()


def random_token_ids(batch_size: int, seq_len: int, *, seed: int, vocab_size: int = 1024):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(vocab_size, (batch_size, seq_len), generator=generator)


def change_suffix(token_ids, prefix_len: int, *, seed: int, vocab_size: int = 1024):
    """保持前 ``prefix_len`` 个 token 不变，把其后的每个 token 都换成不同的值。"""
    generator = torch.Generator().manual_seed(seed)
    changed = token_ids.clone()
    shift = torch.randint(1, vocab_size, changed[:, prefix_len:].shape, generator=generator)
    changed[:, prefix_len:] = (changed[:, prefix_len:] + shift) % vocab_size
    assert torch.equal(changed[:, :prefix_len], token_ids[:, :prefix_len])
    assert (changed[:, prefix_len:] != token_ids[:, prefix_len:]).all()
    return changed


@pytest.fixture(scope="module")
def model() -> GPT:
    return make_model()


# ---------------------------------------------------------------- 形状与边界


def test_default_forward(model):
    token_ids = random_token_ids(2, 256, seed=1)
    assert token_ids.dtype == torch.long
    with torch.inference_mode():
        logits = model(token_ids)
    assert not model.training
    assert logits.shape == (2, 256, 1024)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("seq_len", [1, 7, 100, 255, 256])
def test_accepts_lengths_up_to_limit(model, seq_len):
    token_ids = random_token_ids(3, seq_len, seed=2)
    with torch.inference_mode():
        logits = model(token_ids)
    assert logits.shape == (3, seq_len, model.config.vocab_size)
    assert torch.isfinite(logits).all()


def test_rejects_sequence_longer_than_limit(model):
    token_ids = random_token_ids(2, 257, seed=3)
    with pytest.raises(ValueError, match="max_seq_len=256"):
        model(token_ids)


def test_rejects_empty_sequence(model):
    with pytest.raises(ValueError, match="seq_len"):
        model(torch.empty(2, 0, dtype=torch.long))


@pytest.mark.parametrize("shape", [(256,), (2, 3, 4)])
def test_rejects_wrong_rank(model, shape):
    with pytest.raises(ValueError, match=r"\[batch, seq_len\]"):
        model(torch.zeros(shape, dtype=torch.long))


# ---------------------------------------------------------------- 配置与权重


def test_config_requires_hidden_size_divisible_by_num_heads():
    with pytest.raises(ValueError, match="divisible by num_heads"):
        GPTConfig(hidden_size=130, num_heads=4)


@pytest.mark.parametrize(
    "overrides",
    [{"num_layers": 0}, {"num_heads": -1}, {"hidden_size": 128.0}, {"vocab_size": True}],
    ids=str,
)
def test_config_rejects_values_that_are_not_positive_integers(overrides):
    with pytest.raises(ValueError, match="positive integer"):
        GPTConfig(**overrides)


def test_custom_config():
    config = GPTConfig(
        vocab_size=50, max_seq_len=12, num_layers=3, num_heads=2, hidden_size=16, ffn_size=24
    )
    small = make_model(config)
    with torch.inference_mode():
        logits = small(random_token_ids(4, 12, seed=4, vocab_size=50))
    assert logits.shape == (4, 12, 50)
    assert torch.isfinite(logits).all()
    with pytest.raises(ValueError, match="max_seq_len=12"):
        small(random_token_ids(4, 13, seed=4, vocab_size=50))


def test_same_seed_reproduces_weights_and_logits(model):
    other = make_model()
    for name, weight in model.state_dict().items():
        assert torch.equal(weight, other.state_dict()[name]), name
    token_ids = random_token_ids(2, 64, seed=5)
    with torch.inference_mode():
        assert torch.equal(model(token_ids), other(token_ids))
    assert not torch.equal(make_model(seed=SEED + 1).wte.weight, model.wte.weight)


def test_parameter_count_and_weight_sharing(model):
    assert model.lm_head.weight is model.wte.weight
    assert model.lm_head.bias is None

    c, f, v, t, n = 128, 512, 1024, 256, 2
    attention = (c * 3 * c + 3 * c) + (c * c + c)
    mlp = (c * f + f) + (f * c + c)
    per_block = 2 * c + attention + 2 * c + mlp  # 两个 LayerNorm 各有 2C 个参数
    expected = v * c + t * c + n * per_block + 2 * c  # 输出矩阵与 token embedding 共享，不重复计数
    assert expected == 560_640
    assert sum(p.numel() for p in model.parameters()) == expected

    # 掩码和位置下标不是权重，不进 state_dict，换设备或换实现时只需要搬运权重
    assert not any("mask" in key or "position_ids" in key for key in model.state_dict())


# ---------------------------------------------------------------- 因果性


@pytest.mark.parametrize("prefix_len", [1, 2, 17, 128, 255])
def test_prefix_logits_ignore_suffix(model, prefix_len):
    """同一个模型，固定前缀、只改后缀，前缀每个位置的 logits 不变。"""
    token_ids = random_token_ids(2, 256, seed=6)
    changed = change_suffix(token_ids, prefix_len, seed=7)
    with torch.inference_mode():
        logits, changed_logits = model(token_ids), model(changed)
    # 被掩掉的位置权重恰好是 0，两次计算在前缀上完全相同，所以要求逐位相等，不留容限
    torch.testing.assert_close(
        changed_logits[:, :prefix_len], logits[:, :prefix_len], rtol=0, atol=0
    )
    # 后缀的改动确实传到了输出，上面的相等不是因为输入没变
    assert not torch.equal(changed_logits[:, prefix_len:], logits[:, prefix_len:])


@pytest.mark.parametrize("prefix_len", [1, 128, 255])
def test_prefix_check_detects_missing_mask(model, prefix_len):
    """对照：去掉掩码以后，同样的检查必须能看到前缀的 logits 变了。"""
    leaky = copy.deepcopy(model)
    for block in leaky.blocks:
        block.attn.future_mask.fill_(False)
    token_ids = random_token_ids(2, 256, seed=6)
    changed = change_suffix(token_ids, prefix_len, seed=7)
    with torch.inference_mode():
        diff = (leaky(changed)[:, :prefix_len] - leaky(token_ids)[:, :prefix_len]).abs().max()
    assert diff > 1e-3


@pytest.mark.parametrize("prefix_len", [1, 7, 100, 255])
def test_prefix_logits_match_truncated_input(model, prefix_len):
    """只送入前缀，结果应与完整序列在这些位置上的 logits 一致。"""
    token_ids = random_token_ids(2, 256, seed=8)
    with torch.inference_mode():
        full, truncated = model(token_ids), model(token_ids[:, :prefix_len])
    torch.testing.assert_close(truncated, full[:, :prefix_len], rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------- 注意力


def explicit_attention(
    x, qkv_weight, qkv_bias, proj_weight, proj_bias, num_heads, *, mask=None, scale=None
):
    """不调用模块，逐头按 ``softmax(QKᵀ / √d_head + mask) V`` 计算注意力输出。"""
    seq_len, hidden_size = x.shape[-2:]
    head_size = hidden_size // num_heads
    if mask is None:  # 对角线以上是 -inf，其余是 0
        mask = torch.full((seq_len, seq_len), float("-inf")).triu(diagonal=1)
    if scale is None:
        scale = math.sqrt(head_size)
    c = hidden_size
    q = x @ qkv_weight[:c].T + qkv_bias[:c]
    k = x @ qkv_weight[c : 2 * c].T + qkv_bias[c : 2 * c]
    v = x @ qkv_weight[2 * c :].T + qkv_bias[2 * c :]
    out = torch.empty_like(x)
    for head in range(num_heads):
        channels = slice(head * head_size, (head + 1) * head_size)
        scores = q[..., channels] @ k[..., channels].transpose(-2, -1) / scale + mask
        out[..., channels] = scores.softmax(dim=-1) @ v[..., channels]
    return out @ proj_weight.T + proj_bias


def per_position_attention(x, qkv_weight, qkv_bias, proj_weight, proj_bias, num_heads):
    """另一种写法：位置 t 只拿 0..t 的 K 和 V 做归一化，完全不使用掩码。"""
    seq_len, hidden_size = x.shape[-2:]
    head_size = hidden_size // num_heads
    q, k, v = (x @ qkv_weight.T + qkv_bias).split(hidden_size, dim=-1)
    out = torch.empty_like(x)
    for head in range(num_heads):
        channels = slice(head * head_size, (head + 1) * head_size)
        for t in range(seq_len):
            visible = slice(0, t + 1)
            scores = q[..., t : t + 1, channels] @ k[..., visible, channels].transpose(-2, -1)
            weights = (scores / math.sqrt(head_size)).softmax(dim=-1)
            out[..., t : t + 1, channels] = weights @ v[..., visible, channels]
    return out @ proj_weight.T + proj_bias


def sdpa_attention(x, qkv_weight, qkv_bias, proj_weight, proj_bias, num_heads):
    """第三个参照：PyTorch 自带的 ``scaled_dot_product_attention(is_causal=True)``。"""
    batch_size, seq_len, hidden_size = x.shape
    q, k, v = (
        part.view(batch_size, seq_len, num_heads, -1).transpose(1, 2)
        for part in (x @ qkv_weight.T + qkv_bias).split(hidden_size, dim=-1)
    )
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return out.transpose(1, 2).reshape(batch_size, seq_len, hidden_size) @ proj_weight.T + proj_bias


def make_attention() -> tuple[CausalSelfAttention, tuple]:
    config = GPTConfig(
        vocab_size=16, max_seq_len=8, num_layers=1, num_heads=4, hidden_size=32, ffn_size=64
    )
    torch.manual_seed(SEED)
    attention = CausalSelfAttention(config).eval()
    # 模型默认的小权重让注意力接近均匀，缩放因子或掩码写错也可能看不出来。
    # 这里把权重放大，让每一行的注意力明显偏向少数位置。
    for param in attention.parameters():
        nn.init.normal_(param, std=0.3)
    weights = (
        attention.qkv.weight,
        attention.qkv.bias,
        attention.proj.weight,
        attention.proj.bias,
        attention.num_heads,
    )
    return attention, weights


def attention_input(seq_len: int):
    return torch.randn(3, seq_len, 32, generator=torch.Generator().manual_seed(seq_len))


@pytest.mark.parametrize("seq_len", [1, 2, 5, 8])
def test_attention_matches_explicit_formula(seq_len):
    attention, weights = make_attention()
    x = attention_input(seq_len)
    with torch.inference_mode():
        actual = attention(x)
        for reference in (explicit_attention, per_position_attention, sdpa_attention):
            torch.testing.assert_close(
                actual, reference(x, *weights), rtol=RTOL, atol=ATTENTION_ATOL
            )


def test_explicit_formula_catches_causal_but_wrong_mask():
    """“每个位置只看自己”的掩码仍然满足因果性，能通过前缀检查，但注意力结果是错的。"""
    broken, weights = make_attention()
    broken.future_mask.copy_(~torch.eye(8, dtype=torch.bool))
    x = attention_input(8)
    changed = x.clone()
    changed[:, 4:] = torch.randn(3, 4, 32, generator=torch.Generator().manual_seed(99))
    with torch.inference_mode():
        actual = broken(x)
        # 前缀检查发现不了这个错误
        torch.testing.assert_close(broken(changed)[:, :4], actual[:, :4], rtol=0, atol=0)
        # 显式公式可以
        assert (actual - explicit_attention(x, *weights)).abs().max() > 0.1


WRONG_REFERENCES = {
    "no_mask": {"mask": torch.zeros(8, 8)},
    "one_future_position_visible": {"mask": torch.full((8, 8), float("-inf")).triu(diagonal=2)},
    "scaled_by_sqrt_hidden": {"scale": math.sqrt(32)},
}


@pytest.mark.parametrize("variant", list(WRONG_REFERENCES))
def test_explicit_formula_is_sensitive_to_mask_and_scale(variant):
    """对照：参照公式里的掩码或缩放因子写错时，与模块输出的差远大于容限。"""
    attention, weights = make_attention()
    x = attention_input(8)
    wrong = WRONG_REFERENCES[variant]
    with torch.inference_mode():
        diff = (attention(x) - explicit_attention(x, *weights, **wrong)).abs().max()
    assert diff > 0.1


# ---------------------------------------------------------------- 整模接线


def test_forward_matches_stepwise_reference(model):
    """用 state_dict 里的权重按公式逐步重算前向，核对 block 的接线：

    pre-LN、两处残差相加、最后的 LayerNorm，以及与 token embedding 共享的输出矩阵。
    """
    config = model.config
    weights = model.state_dict()
    token_ids = random_token_ids(2, 16, seed=9)

    def layer_norm(x, name):
        return F.layer_norm(
            x, (config.hidden_size,), weights[name + ".weight"], weights[name + ".bias"]
        )

    with torch.inference_mode():
        x = weights["wte.weight"][token_ids] + weights["wpe.weight"][:16]
        for layer in range(config.num_layers):
            prefix = f"blocks.{layer}."
            h = layer_norm(x, prefix + "ln1")
            x = x + explicit_attention(
                h,
                weights[prefix + "attn.qkv.weight"],
                weights[prefix + "attn.qkv.bias"],
                weights[prefix + "attn.proj.weight"],
                weights[prefix + "attn.proj.bias"],
                config.num_heads,
            )
            h = layer_norm(x, prefix + "ln2")
            h = F.gelu(h @ weights[prefix + "mlp.fc.weight"].T + weights[prefix + "mlp.fc.bias"])
            x = x + h @ weights[prefix + "mlp.proj.weight"].T + weights[prefix + "mlp.proj.bias"]
        expected = layer_norm(x, "ln_f") @ weights["wte.weight"].T
        actual = model(token_ids)

    torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------- GPU（没有 CUDA 时跳过）


@pytest.mark.cuda
def test_cuda_matches_cpu(model):
    """同一组权重搬到 GPU：logits 与 CPU 一致，因果性在 GPU 上同样逐位成立。"""
    token_ids = random_token_ids(2, 256, seed=10)
    changed = change_suffix(token_ids, 128, seed=11)
    cuda_model = copy.deepcopy(model).to("cuda")
    with torch.inference_mode():
        cpu_logits = model(token_ids)
        cuda_logits = cuda_model(token_ids.to("cuda"))
        cuda_changed_logits = cuda_model(changed.to("cuda"))
    assert cuda_logits.device.type == "cuda"
    assert torch.isfinite(cuda_logits).all()
    torch.testing.assert_close(cuda_logits.cpu(), cpu_logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(cuda_changed_logits[:, :128], cuda_logits[:, :128], rtol=0, atol=0)
