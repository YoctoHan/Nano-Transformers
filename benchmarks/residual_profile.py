"""单独采样一次完整前向。这里只统计核函数时间，不用于正式计时。"""

import json
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function


def _label(layer):
    return f"m1c/attention_add/{layer}"


def _mark_add(layer):
    def hook(module, args, kwargs):
        add = kwargs["attention_add"]

        def marked(x, attention):
            with record_function(_label(layer)):
                return add(x, attention)

        return args, {**kwargs, "attention_add": marked}

    return hook


def _inside(event, scope):
    # Chrome trace 的时间单位为微秒，允许时间戳取整时出现几纳秒的误差。
    return (
        event["pid"] == scope["pid"]
        and event["tid"] == scope["tid"]
        and event["ts"] >= scope["ts"] - 0.01
        and event["ts"] + event["dur"] <= scope["ts"] + scope["dur"] + 0.01
    )


def _one(events, name):
    if len(events) != 1:
        raise RuntimeError(f"{name} 应出现 1 次，实际 {len(events)} 次")
    return events[0]


def _external_id(event):
    args = event.get("args", {})
    return args.get("External id", args.get("external id"))


def summarize_trace(trace, impl, layers):
    """通过 CPU 侧算子及发射关联 ID 确认真实 GPU 调用，避免混入其他残差加法。"""
    op_name = {"torch": "aten::add", "cudalab": "cudalab::vector_add"}[impl]
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    total = sum(k["dur"] for k in kernels)
    if total <= 0:
        raise RuntimeError("未采集到 GPU kernel 时间，请检查 CUDA Profiler 和 CUPTI 是否可用")

    rows = []
    seen = set()
    for i in range(layers):
        label = _label(i)
        scope = _one(
            [e for e in events if e.get("cat") == "user_annotation" and e["name"] == label],
            label,
        )
        local = [e for e in events if e.get("cat") == "cpu_op" and _inside(e, scope)]
        op = _one([e for e in local if e["name"] == op_name], f"{label} {op_name}")
        # GPU 异步执行，不能按 GPU 事件是否落在 CPU 时间窗口内来判断归属。
        # Kineto 可提供 CPU op 的 External id 或 CUDA 发射的 correlation。
        external = _external_id(op)
        launches = {
            e["args"]["correlation"]
            for e in events
            if e.get("cat") in ("cuda_runtime", "cuda_driver")
            and _inside(e, scope)
            and e.get("args", {}).get("correlation")
        }
        matches = [
            k for k in kernels
            if (external and _external_id(k) == external)
            or k.get("args", {}).get("correlation") in launches
        ]
        kernel = _one(matches, f"{label} {op_name} 关联的 GPU kernel")
        if id(kernel) in seen:
            raise RuntimeError(f"{label} 与另一层重复关联同一 kernel")
        seen.add(id(kernel))
        if ("vector_add_kernel" in kernel["name"]) != (impl == "cudalab"):
            raise RuntimeError(f"{label} 的 kernel 与 {impl} 不符：{kernel['name']}")
        rows.append({"layer": i, "kernel": kernel["name"], "us": kernel["dur"]})

    custom_calls = sum("vector_add_kernel" in k["name"] for k in kernels)
    if custom_calls != (layers if impl == "cudalab" else 0):
        raise RuntimeError(f"{impl} 整模 vector_add_kernel 调用数异常：{custom_calls}")
    target = sum(row["us"] for row in rows)
    return {
        "calls": len(rows),
        "target_us": target,
        "total_us": total,
        "share_pct": 100 * target / total,
        "layers": rows,
    }


def profile_forward(model, token_ids, impl: str, trace_path: Path) -> dict:
    """调用方负责预热、eval 和 inference_mode。仅在采样期间注册标记。"""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize(token_ids.device)
    with ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            stack.enter_context(block.register_forward_pre_hook(_mark_add(i), with_kwargs=True))
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            model(token_ids, residual_add=impl)
            torch.cuda.synchronize(token_ids.device)
    prof.export_chrome_trace(str(trace_path))
    try:
        return summarize_trace(json.loads(trace_path.read_text()), impl, len(model.blocks))
    except RuntimeError as exc:
        raise RuntimeError(f"{trace_path}: {exc}") from exc
