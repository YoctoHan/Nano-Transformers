"""M1-D 独立的分支验证。每个采样窗口只调用一次算子，计时由另一个进程完成。"""

import json

import torch
from torch.profiler import ProfilerActivity, profile

import cudalab


def trace(label, *, n=1024, dtype=torch.float32, da=0, db=0, scalar=False):
    a = torch.randn(n + da, device="cuda", dtype=dtype)[da:]
    b = torch.randn(n + db, device="cuda", dtype=dtype)[db:]
    fn = cudalab.vector_add if scalar else cudalab.vector_add_float4
    fn(a, b)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out = fn(a, b)
        torch.cuda.synchronize()

    torch.testing.assert_close(out, torch.add(a, b), rtol=0, atol=0)
    residues = [t.data_ptr() % 16 for t in (a, b, out)]
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    packed = not scalar and dtype == torch.float32 and not any(residues)
    expected = "vector_add_float4_kernel" if packed else "vector_add_kernel"
    if (n and (len(names) != 1 or expected not in names[0])) or (not n and names):
        raise RuntimeError(f"{label} expected {expected if n else 'no kernel'}, got {names}")
    return dict(case=label, n=n, dtype=str(dtype), ptr_mod16=residues, cuda_events=names)


def main():
    torch.manual_seed(0)
    rows = [
        trace("baseline", scalar=True),
        trace("aligned"),
        trace("tail", n=(1 << 20) + 3),
        trace("a_offset", da=1),
        trace("b_offset", db=1),
        trace("realigned", da=4, db=4),
        trace("fp16", dtype=torch.float16),
        trace("bf16", dtype=torch.bfloat16),
        trace("fp64", dtype=torch.float64),
        trace("empty", n=0),
    ]
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
