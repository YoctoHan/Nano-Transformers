"""只切换注意力后的残差。CPU 用例不依赖已编译的 cudalab 扩展。"""

import sys

import pytest
import torch

from benchmarks.bench_residual import capture, summarize
from nano_transformers import GPT, GPTConfig
from nano_transformers.gpt import Block


@pytest.fixture
def model():
    return GPT(GPTConfig()).eval()


def test_default_needs_no_extension(model, monkeypatch):
    # 即使这台机器已经安装了扩展，也要覆盖扩展不可导入的场景。
    monkeypatch.setitem(sys.modules, "cudalab", None)
    ids = torch.arange(8).reshape(2, 4)
    with torch.inference_mode():
        torch.testing.assert_close(model(ids), model(ids, residual_add="torch"), rtol=0, atol=0)
        with pytest.raises(ValueError, match="residual_add"):
            model(ids, residual_add="unknown")
        with pytest.raises(RuntimeError, match="CUDA"):
            model(ids, residual_add="cudalab")


def test_cudalab_requires_eval_and_inference_mode(model):
    ids = torch.arange(8).reshape(2, 4)
    with torch.no_grad(), pytest.raises(RuntimeError, match="inference_mode"):
        model(ids, residual_add="cudalab")
    model.train()
    with torch.inference_mode(), pytest.raises(RuntimeError, match="eval"):
        model(ids, residual_add="cudalab")


def test_only_attention_residual_uses_selected_function():
    block = Block(GPTConfig()).eval()
    x = torch.randn(2, 7, 128)
    with torch.inference_mode():
        # 故意用减法，能发现选择器接在了错误的位置或调换了两个操作数。
        hidden = x - block.attn(block.ln1(x))
        expected = hidden + block.mlp(block.ln2(hidden))
        actual = block(x, attention_add=torch.sub)
    torch.testing.assert_close(actual, expected)


@torch.inference_mode()
def test_validation_hooks_capture_real_pairs_and_leave_forward_unchanged(model):
    ids = torch.arange(12).reshape(2, 6)
    pairs, outputs = capture(model, ids, "torch")
    for i, block in enumerate(model.blocks):
        assert not block._forward_pre_hooks and not block._forward_hooks
        assert pairs[i][0].shape == (2, 6, 128)
        torch.testing.assert_close(torch.add(*pairs[i]), outputs[f"residual_{i}"])
    torch.testing.assert_close(model(ids), outputs["logits"])
    with pytest.raises(ValueError, match="residual_add"):
        capture(model, ids, "unsupported")
    assert all(not b._forward_pre_hooks and not b._forward_hooks for b in model.blocks)


def test_relative_difference_uses_paired_rounds():
    # 两组各自的中位数相等，但逐轮相对差的中位数为 +20%。
    rows = [
        {name: {"add_us": t, "forward_ms": t} for name, t in zip(("torch", "cudalab"), pair)}
        for pair in ((10, 12), (20, 30), (30, 20))
    ]
    assert summarize(rows)["relative_pct"]["forward_ms"]["median"] == pytest.approx(20)


@pytest.mark.cuda
def test_cuda_missing_extension_never_falls_back(model, monkeypatch):
    monkeypatch.setitem(sys.modules, "cudalab", None)
    model.cuda()
    ids = torch.arange(8, device="cuda").reshape(2, 4)
    with torch.inference_mode(), pytest.raises(ImportError, match="cudalab"):
        model(ids, residual_add="cudalab")


@pytest.mark.cuda
@pytest.mark.parametrize("length", [256, 32])
def test_cuda_switch_calls_extension_once_per_layer(model, length, monkeypatch):
    import cudalab

    model.cuda()
    ids = torch.randint(model.config.vocab_size, (2, length), device="cuda")
    calls = []
    original = cudalab.vector_add

    def checked_add(a, b):
        assert a.device == b.device == ids.device
        assert a.shape == b.shape == (2, length, model.config.hidden_size)
        assert a.dtype == b.dtype == torch.float32
        assert a.is_contiguous() and b.is_contiguous()
        calls.append(a.shape)
        return original(a, b)

    monkeypatch.setattr(cudalab, "vector_add", checked_add)
    with torch.inference_mode():
        expected = model(ids)
        assert not calls
        actual = model(ids, residual_add="cudalab")
        assert len(calls) == len(model.blocks)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
