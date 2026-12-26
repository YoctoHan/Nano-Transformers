"""补充观察，不属于正式口径。正式数据只来自原样执行的 ``benchmarks/bench_vector_add.py``。

在 CUDA 环境的仓库根目录执行::

    .venv/bin/python experiments/m1a_vector_add_baseline/extra_checks.py

1. 调换测量顺序。正式脚本每组输入都先测 ``cudalab.vector_add`` 再测 ``torch.add``，
   这里反过来，看先后顺序是否影响结论。计时仍然调用 ``cudalab.bench.benchmark``。
2. 同一批调用同时记两个时间：CUDA Event 之间的时间，和 CPU 侧把 100 次调用发射出去
   所用的墙上时间。两者接近说明 GPU 在等 CPU，该组输入由主机侧开销主导；
   Event 时间明显更长说明由 GPU 执行时间主导。

两部分都沿用预热 10 次、连续 100 次取均值的口径。
"""

import time

import torch

import cudalab
from cudalab.bench import benchmark

SIZES = (1 << 16, 1 << 20, 1 << 24, 1 << 28)
DTYPES = (torch.float32, torch.float16)


def event_and_launch_ms(fn, *args, warmup: int = 10, iters: int = 100) -> tuple[float, float]:
    """与 ``cudalab.bench.benchmark`` 相同的调用序列，额外记录 CPU 侧发射循环的耗时。"""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    launch_start = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    launch_end = time.perf_counter()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters, (launch_end - launch_start) * 1e3 / iters


def inputs():
    for dtype in DTYPES:
        for n in SIZES:
            a = torch.randn(n, device="cuda", dtype=dtype)
            b = torch.randn(n, device="cuda", dtype=dtype)
            yield n, str(dtype).removeprefix("torch."), a, b


def main():
    print(f"device: {torch.cuda.get_device_name()}")

    print()
    print("[1] swapped order: torch.add is measured before cudalab.vector_add")
    print(f"{'N':>12} {'dtype':>9} | {'cudalab ms':>11} {'torch ms':>11} {'rel diff':>9}")
    for n, dtype, a, b in inputs():
        ms_ref = benchmark(torch.add, a, b)
        ms_ours = benchmark(cudalab.vector_add, a, b)
        print(f"{n:>12} {dtype:>9} | {ms_ours:>11.6f} {ms_ref:>11.6f} {(ms_ours / ms_ref - 1) * 100:>+8.1f}%")

    print()
    print("[2] CUDA event time vs CPU-side launch time of the same 100 calls (ms per call)")
    print(
        f"{'N':>12} {'dtype':>9} | {'cudalab event':>13} {'launch':>10} | "
        f"{'torch event':>11} {'launch':>10}"
    )
    for n, dtype, a, b in inputs():
        ours_event, ours_launch = event_and_launch_ms(cudalab.vector_add, a, b)
        ref_event, ref_launch = event_and_launch_ms(torch.add, a, b)
        print(
            f"{n:>12} {dtype:>9} | {ours_event:>13.6f} {ours_launch:>10.6f} | "
            f"{ref_event:>11.6f} {ref_launch:>10.6f}"
        )


if __name__ == "__main__":
    main()
