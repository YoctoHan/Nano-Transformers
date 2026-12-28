import pytest
import torch

# 整个文件都需要 GPU 和编译好的扩展。没有 CUDA 的机器上由 conftest 跳过，
# 并且不在收集阶段加载 _C，否则还没开始跳过就会因为导入失败而报错。
pytestmark = pytest.mark.cuda

if torch.cuda.is_available():
    import cudalab

DTYPES = [torch.float32, torch.float64, torch.float16, torch.bfloat16]
SIZES = [1, 7, 256, 1000, 1 << 20, (1 << 20) + 3]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).removeprefix("torch."))
@pytest.mark.parametrize("n", SIZES)
def test_matches_torch(n, dtype):
    a = torch.randn(n, device="cuda", dtype=dtype)
    b = torch.randn(n, device="cuda", dtype=dtype)
    torch.testing.assert_close(cudalab.vector_add(a, b), a + b)


def test_multi_dim():
    a = torch.randn(4, 5, 6, device="cuda")
    b = torch.randn(4, 5, 6, device="cuda")
    out = cudalab.vector_add(a, b)
    assert out.shape == a.shape
    torch.testing.assert_close(out, a + b)


def test_empty():
    a = torch.empty(0, device="cuda")
    assert cudalab.vector_add(a, a).numel() == 0


def test_rejects_cpu_tensor():
    # 只注册了 CUDA 实现，CPU 张量会被 dispatcher 直接拒绝
    a = torch.randn(8)
    with pytest.raises(NotImplementedError):
        cudalab.vector_add(a, a)


def test_rejects_non_contiguous():
    a = torch.randn(16, 8, device="cuda").t()
    with pytest.raises(RuntimeError, match="contiguous"):
        cudalab.vector_add(a, a)


def test_rejects_shape_mismatch():
    a = torch.randn(8, device="cuda")
    b = torch.randn(9, device="cuda")
    with pytest.raises(RuntimeError, match="same shape"):
        cudalab.vector_add(a, b)


def check_float4(a, b):
    ref = torch.add(a, b)
    scalar = cudalab.vector_add(a, b)
    out = cudalab.vector_add_float4(a, b)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(out, scalar, rtol=0, atol=0)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 6, 7, 1023, 1024, 1025, 1031])
def test_float4_tail_and_block_boundary(n):
    # 1025 是一整块加一个尾元素，1031 是跨两块的 257 组加三个尾元素。
    check_float4(torch.randn(n, device="cuda"), torch.randn(n, device="cuda"))


@pytest.mark.parametrize("offset_a,offset_b", [(1, 0), (0, 1), (4, 4)])
def test_float4_storage_offsets(offset_a, offset_b):
    # 切片保持连续，偏移 1 个 float 会破坏 16 字节对齐，偏移 4 个则重新对齐。
    a = torch.randn(1024 + offset_a, device="cuda")[offset_a:]
    b = torch.randn(1024 + offset_b, device="cuda")[offset_b:]
    assert a.is_contiguous() and b.is_contiguous()
    assert (a.data_ptr() % 16, b.data_ptr() % 16) == (4 * offset_a % 16, 4 * offset_b % 16)
    check_float4(a, b)


@pytest.mark.parametrize("dtype", DTYPES)
def test_float4_multidim_and_dtype_fallback(dtype):
    a = torch.randn(2, 32, 128, device="cuda", dtype=dtype)
    check_float4(a, torch.randn_like(a))


def test_float4_nondefault_stream():
    with torch.cuda.stream(torch.cuda.Stream()):
        a = torch.randn(65537, device="cuda")
        check_float4(a, torch.randn_like(a))


def test_float4_invalid_inputs():
    add = cudalab.vector_add_float4
    a = torch.randn(8, 8, device="cuda")
    cpu = a.cpu()
    with pytest.raises(NotImplementedError):
        add(cpu, cpu)
    for b in (cpu, a.t(), a.flatten(), a.half()):
        with pytest.raises(RuntimeError):
            add(a, b)
    with pytest.raises(RuntimeError):
        add(a.int(), a.int())
    if torch.cuda.device_count() > 1:
        other = a.to("cuda:1" if a.get_device() == 0 else "cuda:0")
        with pytest.raises(RuntimeError):
            add(a, other)
