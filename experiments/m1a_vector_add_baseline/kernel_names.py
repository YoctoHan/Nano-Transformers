"""补充观察：两种实现各自发射了哪个 CUDA kernel，grid 和 block 多大。

用 PyTorch Profiler 记录一次调用，只读结构信息（kernel 名称、grid、block），由此算出
每个线程处理几个元素。Profiler 自身有开销，这里的结果不用于计时。

在 CUDA 环境的仓库根目录执行::

    .venv/bin/python experiments/m1a_vector_add_baseline/kernel_names.py
"""

import json
import os
import tempfile

import torch
from torch.profiler import ProfilerActivity, profile

import cudalab

N = 1 << 20
DTYPES = (torch.float32, torch.float16)


def traced_kernels(fn, *args) -> list[dict]:
    """返回一次 ``fn(*args)`` 期间 Profiler 记录到的 CUDA kernel 事件。"""
    for _ in range(10):
        fn(*args)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn(*args)
        torch.cuda.synchronize()

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trace.json")
        prof.export_chrome_trace(path)
        with open(path) as f:
            trace = json.load(f)
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    return [e for e in events if e.get("cat") == "kernel"]


def main():
    print(f"device: {torch.cuda.get_device_name()}, N = {N}")
    for dtype in DTYPES:
        a = torch.randn(N, device="cuda", dtype=dtype)
        b = torch.randn(N, device="cuda", dtype=dtype)
        for label, fn in (("cudalab.vector_add", cudalab.vector_add), ("torch.add", torch.add)):
            print()
            print(f"{label}, {str(dtype).removeprefix('torch.')}")
            kernels = traced_kernels(fn, a, b)
            if not kernels:
                print("  no CUDA kernel event was recorded")
            for event in kernels:
                args = event.get("args", {})
                grid, block = args.get("grid"), args.get("block")
                print(f"  kernel: {event['name']}")
                print(f"  grid: {grid}, block: {block}")
                if grid and block:
                    threads = grid[0] * grid[1] * grid[2] * block[0] * block[1] * block[2]
                    print(f"  threads: {threads}, elements per thread: {N / threads:g}")


if __name__ == "__main__":
    main()
