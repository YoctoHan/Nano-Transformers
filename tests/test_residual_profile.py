"""合成 Kineto 事件，仅验证关联和统计逻辑，不模拟 GPU 实测结果。"""

import pytest

from benchmarks.residual_profile import summarize_trace


def _event(cat, name, ts, dur, **args):
    return dict(ph="X", pid=1, tid=1, cat=cat, name=name, ts=ts, dur=dur, args=args)


def _trace(impl):
    op, kernel = (
        ("cudalab::vector_add", "void cudalab::vector_add_kernel<float>")
        if impl == "cudalab" else ("aten::add", "elementwise_kernel")
    )
    # 目标 kernel 在 CPU 标记结束后才执行。另一次同名加法只计入分母。
    return {"traceEvents": [
        _event("user_annotation", "m1c/attention_add/0", 0, 10),
        _event("cpu_op", op, 1, 8, **{"External id": 11}),
        _event("kernel", kernel, 100, 2, **{"External id": 11}),
        _event("user_annotation", "m1c/attention_add/1", 20, 10),
        _event("cpu_op", op, 21, 8),
        _event("cuda_runtime", "cudaLaunchKernel", 22, 4, correlation=42),
        _event("kernel", kernel, 102, 3, correlation=42),
        _event("cpu_op", "aten::add", 31, 8, **{"External id": 33}),
        _event("kernel", "elementwise_kernel", 105, 5, **{"External id": 33}),
        _event("kernel", "gemm", 110, 10),
        _event("gpu_memcpy", "memcpy", 120, 10),
    ]}


@pytest.mark.parametrize("impl", ["torch", "cudalab"])
def test_profile_only_counts_target_per_layer(impl):
    summary = summarize_trace(_trace(impl), impl, 2)
    assert summary["calls"] == 2
    assert [row["us"] for row in summary["layers"]] == [2, 3]
    assert summary["target_us"] == 5
    assert summary["total_us"] == 20
    assert summary["share_pct"] == 25


@pytest.mark.parametrize("fault", ["missing", "twice", "fallback", "extra", "no_cuda"])
def test_profile_rejects_incomplete_or_ambiguous_evidence(fault):
    trace = _trace("cudalab")
    events = trace["traceEvents"]
    if fault == "missing":
        events.pop(2)
    elif fault == "twice":
        events.append(events[2].copy())
    elif fault == "fallback":
        events[2]["name"] = "elementwise_kernel"
    elif fault == "extra":
        events.append(_event("kernel", "vector_add_kernel", 130, 2))
    else:
        trace["traceEvents"] = [e for e in events if e["cat"] != "kernel"]
    with pytest.raises(RuntimeError):
        summarize_trace(trace, "cudalab", 2)
