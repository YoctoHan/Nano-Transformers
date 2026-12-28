"""前向示例，在仓库根目录执行::

    python -m nano_transformers

固定随机种子，在 FP32、``eval()`` 和 ``torch.inference_mode()`` 下把 ``[2, 256]`` 的 token IDs
送进默认配置的模型，打印 logits 的形状和几个摘要数值，方便在不同机器上对照。
"""

import argparse

import torch

from .gpt import GPT, GPTConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="小型 GPT 参考模型的单次前向示例")
    parser.add_argument("--seed", type=int, default=0, help="随机种子，同时决定权重和输入")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--device", default="cpu", help="例如 cpu 或 cuda")
    parser.add_argument(
        "--residual-add", choices=("torch", "cudalab"), default="torch",
        help="注意力后的残差加法实现，cudalab 需使用 --device cuda 并编译扩展",
    )
    args = parser.parse_args()

    config = GPTConfig()
    # 权重和输入都在 CPU 上按同一个种子生成，再搬到目标设备，保证各设备拿到的数值相同
    torch.manual_seed(args.seed)
    model = GPT(config).eval().to(args.device)
    token_ids = torch.randint(config.vocab_size, (args.batch_size, args.seq_len)).to(args.device)

    with torch.inference_mode():
        logits = model(token_ids, residual_add=args.residual_add)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"torch {torch.__version__} | device {logits.device} | seed {args.seed}")
    print(f"attention residual: {args.residual_add}")
    print(f"config: {config}")
    print(f"parameters: {num_params:,}")
    print(f"token_ids: shape {tuple(token_ids.shape)}, dtype {token_ids.dtype}")
    print(f"logits: shape {tuple(logits.shape)}, dtype {logits.dtype}")
    print(f"logits finite: {bool(torch.isfinite(logits).all())}")
    print(
        f"logits mean {logits.mean().item():+.6f} | std {logits.std().item():.6f} | "
        f"abs max {logits.abs().max().item():.6f}"
    )


if __name__ == "__main__":
    main()
