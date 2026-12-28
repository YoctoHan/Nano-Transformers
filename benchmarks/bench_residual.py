"""Issue #4. 在仓库根目录分别运行 python -m benchmarks.bench_residual measure 和 profile。"""

import argparse
import json
import platform
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median

import torch

from nano_transformers import GPT, GPTConfig

IMPLS = ("torch", "cudalab")
WARMUP, ITERS = 10, 100
RTOL, ATOL = 1e-5, 1e-5


def capture(model, ids, impl):
    """只在校验时截取真实操作数和每层输出。计时前卸载所有 hook。"""
    pairs, outputs = {}, {}
    shape = (*ids.shape, model.config.hidden_size)

    def intercept(layer, module, args, kwargs):
        add = kwargs["attention_add"]

        def checked(x, attn):
            if layer in pairs:
                raise RuntimeError(f"block {layer}: duplicate attention residual")
            for t in (x, attn):
                if (t.shape != shape or t.device != ids.device
                        or t.dtype != torch.float32 or not t.is_contiguous()):
                    raise ValueError(
                        f"block {layer}: expected contiguous {shape} FP32 on {ids.device}, "
                        f"got {t.shape} {t.dtype} {t.device} stride={t.stride()}"
                    )
            pairs[layer] = (x, attn)
            out = add(x, attn)
            outputs[f"residual_{layer}"] = out
            return out

        return args, {**kwargs, "attention_add": checked}

    def save(layer, module, args, out):
        outputs[f"block_{layer}"] = out

    with ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            stack.enter_context(block.register_forward_pre_hook(
                partial(intercept, i), with_kwargs=True
            ))
            stack.enter_context(block.register_forward_hook(partial(save, i)))
        outputs["logits"] = model(ids, residual_add=impl)
    if len(pairs) != len(model.blocks):
        raise RuntimeError(f"{impl}: missing attention residual")
    return pairs, outputs


def validate(model, ids):
    pairs, expected = capture(model, ids, "torch")
    _, actual = capture(model, ids, "cudalab")
    errors = {}
    for key, ref in expected.items():
        if not torch.isfinite(ref).all():
            raise ValueError(f"non-finite reference {key}")
        torch.testing.assert_close(actual[key], ref, rtol=RTOL, atol=ATOL, msg=key)
        errors[key] = (actual[key] - ref).abs().max().item()
    # 独立加法复用第一层同一对张量。没有为切换实现而做 contiguous 或 clone。
    return pairs[0], errors


def measure(model, ids, pair, rounds):
    from cudalab import vector_add
    from cudalab.bench import benchmark

    adds = {"torch": torch.add, "cudalab": vector_add}
    forwards = {name: partial(model, residual_add=name) for name in IMPLS}
    rows = []
    for i in range(rounds):
        order = IMPLS if i % 2 == 0 else IMPLS[::-1]
        row = {name: {} for name in order}
        for name in order:
            ms = benchmark(adds[name], *pair, warmup=WARMUP, iters=ITERS)
            row[name]["add_us"] = ms * 1000
        for name in order:
            ms = benchmark(forwards[name], ids, warmup=WARMUP, iters=ITERS)
            row[name]["forward_ms"] = ms
            row[name]["tokens_s"] = ids.numel() * 1000 / ms
        rows.append(row)
    return rows


def stats(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def summarize(rows):
    summary = {
        name: {k: stats([r[name][k] for r in rows]) for k in rows[0][name]}
        for name in IMPLS
    }
    summary["relative_pct"] = {
        k: stats([(r["cudalab"][k] / r["torch"][k] - 1) * 100 for r in rows])
        for k in ("add_us", "forward_ms")
    }
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("measure", "profile"))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("build/m1c"))
    args = parser.parse_args()
    if args.rounds < 3:
        parser.error("at least 3 rounds required")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU and a release build of cudalab are required")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    config = GPTConfig()
    model = GPT(config).float().eval().cuda()
    tokens = torch.randint(config.vocab_size, (2, 256))
    result = {
        "mode": args.mode, "seed": 0, "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": platform.python_version(), "gpu": torch.cuda.get_device_name(),
        "dtype": "float32", "rtol": RTOL, "atol": ATOL, "warmup": WARMUP, "cases": [],
    }
    if args.mode == "measure":
        result.update(rounds=args.rounds, iterations=ITERS)

    # 两种长度全部校验通过，才允许任一组开始测量。
    inputs = []
    for length in (256, 32):
        ids = tokens[:, :length].contiguous().cuda()
        pair, errors = validate(model, ids)
        case = {"shape": list(pair[0].shape), "max_abs_error": errors}
        print(case, flush=True)
        result["cases"].append(case)
        inputs.append((case, ids, pair))

    for case, ids, pair in inputs:
        if args.mode == "measure":
            case["rounds"] = measure(model, ids, pair, args.rounds)
            case["summary"] = summarize(case["rounds"])
            print(case["shape"], case["summary"], flush=True)
        else:
            from .residual_profile import profile_forward

            case["profiles"] = {}
            for name in IMPLS:
                for _ in range(WARMUP):
                    model(ids, residual_add=name)
                dest = args.output / f"T{ids.size(1)}_{name}.trace.json"
                profile = profile_forward(model, ids, name, dest)
                case["profiles"][name] = profile
                print(case["shape"], name, profile, flush=True)

    output = args.output / f"{args.mode}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
