import argparse
import json
from pathlib import Path
from statistics import median

import torch

import cudalab
from cudalab.bench import benchmark


def main():
    print(f"device: {torch.cuda.get_device_name()}")
    header = f"{'N':>12} {'dtype':>9} | {'cudalab ms':>10} {'GB/s':>7} | {'torch ms':>10} {'GB/s':>7}"
    print(header)
    print("-" * len(header))

    for dtype in (torch.float32, torch.float16):
        for n in (1 << 16, 1 << 20, 1 << 24, 1 << 28):
            a = torch.randn(n, device="cuda", dtype=dtype)
            b = torch.randn(n, device="cuda", dtype=dtype)
            # 读 a、b + 写 out，共 3 次全量访存
            nbytes = 3 * n * a.element_size()

            ms_ours = benchmark(cudalab.vector_add, a, b)
            ms_ref = benchmark(torch.add, a, b)
            print(
                f"{n:>12} {str(dtype).removeprefix('torch.'):>9} | "
                f"{ms_ours:>10.4f} {nbytes / ms_ours / 1e6:>7.1f} | "
                f"{ms_ref:>10.4f} {nbytes / ms_ref / 1e6:>7.1f}"
            )


SEED, WARMUP, ITERS = 0, 10, 100


def _stats(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def _measure(n, rounds):
    paths = {"scalar": cudalab.vector_add, "float4": cudalab.vector_add_float4, "torch": torch.add}
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn_like(a)
    nbytes = 3 * n * a.element_size()
    ref = torch.add(a, b)
    for name in ("scalar", "float4"):
        torch.testing.assert_close(paths[name](a, b), ref, atol=0, rtol=0, msg=f"{name}, N={n}")
    del ref

    # 正序和逆序分别循环移位，每三轮内各实现都在每个位置出现一次。
    names = list(paths)
    orders = [seq[i:] + seq[:i] for seq in (names, names[::-1]) for i in range(3)]
    runs = []
    for i in range(rounds):
        order = orders[i % len(orders)]
        ms = {
            name: benchmark(paths[name], a, b, warmup=WARMUP, iters=ITERS)
            for name in order
        }
        runs.append({"round": i + 1, "order": order, "ms": ms, "speedup": ms["scalar"] / ms["float4"]})

    summary = {}
    for name in paths:
        times = _stats([r["ms"][name] for r in runs])
        gb_s = nbytes / times["median"] / 1e6
        summary[name] = {"ms": times, "gb_s": gb_s}
        print(f"{n:>10} {name:>6}  {times['median']:.6f} ms "
              f"[{times['min']:.6f}, {times['max']:.6f}]  {gb_s:.1f} GB/s")
    ratio = _stats([r["speedup"] for r in runs])
    summary["speedup"] = ratio
    print(f"  scalar / float4: {ratio['median']:.4f}x [{ratio['min']:.4f}, {ratio['max']:.4f}]")
    return {"n": n, "bytes": nbytes, "runs": runs, "summary": summary}


def cli():
    parser = argparse.ArgumentParser(description="向量加法基线或 FP32 float4 对照")
    parser.add_argument("--float4", action="store_true", help="对照 scalar、float4 和 torch.add")
    parser.add_argument("--rounds", type=int, help="对照轮数，默认 6，须为 3 的正整数倍")
    parser.add_argument("--output", type=Path, help="逐轮数据及汇总 JSON")
    args = parser.parse_args()
    if not args.float4:
        if args.rounds is not None or args.output is not None:
            parser.error("--rounds 和 --output 仅用于 --float4")
        return main()
    rounds = 6 if args.rounds is None else args.rounds
    if rounds < 3 or rounds % 3:
        parser.error("--rounds 须为 3 的正整数倍，以平衡执行顺序")

    torch.manual_seed(SEED)
    metadata = {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "dtype": "float32", "seed": SEED, "rounds": rounds, "timer": "CUDA Event",
        "warmup": WARMUP, "iters": ITERS, "rtol": 0, "atol": 0,
    }
    print(json.dumps(metadata))
    sizes = (1 << 16, 1 << 20, 1 << 24, 1 << 28, (1 << 20) + 3)
    cases = [_measure(n, rounds) for n in sizes]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {"metadata": metadata, "cases": cases}
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli()
