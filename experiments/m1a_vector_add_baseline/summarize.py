"""把 ``benchmarks/bench_vector_add.py`` 的多轮输出汇总成 Markdown 表格。

在仓库根目录执行，只用标准库::

    python experiments/m1a_vector_add_baseline/summarize.py \\
        experiments/m1a_vector_add_baseline/raw/formal/run*.txt

每个文件是一轮（一个独立进程）的原样输出。脚本逐轮计算相对差
``(t_cudalab / t_torch - 1) × 100%``，再对三轮取中位数和范围。

计时脚本把毫秒数打印到小数点后 4 位，小数组的耗时只有 0.01 ms 左右，直接读只剩两三位
有效数字。同一行的 GB/s 是由未舍入的耗时算出来的，有效数字更多，所以这里从两列分别
反推耗时所在的区间，取较窄的一个，并检查两列是否互相吻合。
"""

import re
import statistics
import sys
from pathlib import Path

ELEMENT_SIZE = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
ROW = re.compile(
    r"^\s*(?P<n>\d+)\s+(?P<dtype>\w+)\s*\|\s*(?P<ours_ms>[\d.]+)\s+(?P<ours_gbps>[\d.]+)"
    r"\s*\|\s*(?P<ref_ms>[\d.]+)\s+(?P<ref_gbps>[\d.]+)\s*$"
)


def logical_megabytes(n: int, dtype: str) -> float:
    """两读一写的逻辑访存量，单位 10^6 字节。GB/s = 该值 / 毫秒数。"""
    return 3 * n * ELEMENT_SIZE[dtype] / 1e6


def recover_ms(n: int, dtype: str, ms_text: str, gbps_text: str) -> float:
    """由打印出来的毫秒数和 GB/s 反推耗时，取两者中更精确的一个。"""

    def interval(text: str) -> tuple[float, float]:
        half_step = 0.5 * 10 ** -len(text.partition(".")[2])
        return float(text) - half_step, float(text) + half_step

    megabytes = logical_megabytes(n, dtype)
    ms_low, ms_high = interval(ms_text)
    gbps_low, gbps_high = interval(gbps_text)
    from_gbps_low, from_gbps_high = megabytes / gbps_high, megabytes / gbps_low

    # 两列描述的是同一个数，区间必须相交，否则说明解析或公式有误
    slack = 1e-9
    if from_gbps_low > ms_high + slack or from_gbps_high < ms_low - slack:
        raise ValueError(f"ms and GB/s disagree for N={n} {dtype}: {ms_text} ms vs {gbps_text} GB/s")

    if from_gbps_high - from_gbps_low < ms_high - ms_low:
        return megabytes / float(gbps_text)
    return float(ms_text)


def parse_run(path: Path) -> tuple[str, dict]:
    device = "unknown"
    rows = {}
    for line in path.read_text().splitlines():
        if line.startswith("device:"):
            device = line.split(":", 1)[1].strip()
            continue
        match = ROW.match(line)
        if match is None:
            continue
        n, dtype = int(match["n"]), match["dtype"]
        rows[(dtype, n)] = (
            recover_ms(n, dtype, match["ours_ms"], match["ours_gbps"]),
            recover_ms(n, dtype, match["ref_ms"], match["ref_gbps"]),
        )
    if not rows:
        raise ValueError(f"no benchmark rows found in {path}")
    return device, rows


def fmt_ms(value: float) -> str:
    return f"{value:.5f}" if value < 0.1 else f"{value:.4f}"


def fmt_range(values: list[float], fmt) -> str:
    return f"{fmt(statistics.median(values))}（{fmt(min(values))}～{fmt(max(values))}）"


def fmt_pct(value: float) -> str:
    return f"{value:+.1f}%"


def log2_label(n: int) -> str:
    return f"2^{n.bit_length() - 1}" if n & (n - 1) == 0 else str(n)


def main(paths: list[str]) -> None:
    if not paths:
        sys.exit(__doc__)
    runs = [parse_run(Path(p)) for p in paths]
    devices = sorted({device for device, _ in runs})
    keys = list(runs[0][1])
    for _, rows in runs:
        if list(rows) != keys:
            raise ValueError("runs do not cover the same (dtype, N) groups")

    summary = []
    for key in keys:
        dtype, n = key
        ours = [rows[key][0] for _, rows in runs]
        ref = [rows[key][1] for _, rows in runs]
        rel = [(o / r - 1) * 100 for o, r in zip(ours, ref)]
        summary.append(
            {
                "dtype": dtype,
                "n": n,
                "ours": ours,
                "ref": ref,
                "rel": rel,
                "rel_median": statistics.median(rel),
                "rel_spread": max(rel) - min(rel),
                "same_sign": all(x > 0 for x in rel) or all(x < 0 for x in rel),
            }
        )

    print(f"设备：{'、'.join(devices)}。共 {len(runs)} 轮，每轮每组预热 10 次、计时 100 次取均值。")
    print()
    print("### 汇总（按相对差中位数的绝对值从大到小）")
    print()
    print(
        "| dtype | N | cudalab ms（中位数及范围） | torch ms（同左） | 相对差（同左） | 相对差极差 "
        "| 方向一致 | 超过波动 | cudalab GB/s | torch GB/s |"
    )
    print("|---|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|")
    for row in sorted(summary, key=lambda r: abs(r["rel_median"]), reverse=True):
        megabytes = logical_megabytes(row["n"], row["dtype"])
        beyond_noise = row["same_sign"] and abs(row["rel_median"]) > row["rel_spread"]
        print(
            f"| {row['dtype']} | {log2_label(row['n'])} "
            f"| {fmt_range(row['ours'], fmt_ms)} | {fmt_range(row['ref'], fmt_ms)} "
            f"| {fmt_range(row['rel'], fmt_pct)} | {row['rel_spread']:.1f} 个百分点 "
            f"| {'是' if row['same_sign'] else '否'} | {'是' if beyond_noise else '否'} "
            f"| {megabytes / statistics.median(row['ours']):.1f} "
            f"| {megabytes / statistics.median(row['ref']):.1f} |"
        )

    print()
    print("### 逐轮数据")
    print()
    header = "| dtype | N |"
    align = "|---|---:|"
    for index in range(1, len(runs) + 1):
        header += f" 第 {index} 轮 cudalab ms | 第 {index} 轮 torch ms | 第 {index} 轮相对差 |"
        align += "---:|---:|---:|"
    print(header)
    print(align)
    for row in summary:
        line = f"| {row['dtype']} | {log2_label(row['n'])} |"
        for ours, ref, rel in zip(row["ours"], row["ref"], row["rel"]):
            line += f" {fmt_ms(ours)} | {fmt_ms(ref)} | {fmt_pct(rel)} |"
        print(line)


if __name__ == "__main__":
    main(sys.argv[1:])
