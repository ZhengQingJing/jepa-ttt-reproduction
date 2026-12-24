"""Explain Reacher terminal-score and strict-hit differences from paired logs.

For the wrapped two-angle vector q, the reward is exp(-mean(q**2) / 2).
Invert the recorded score separately for every trial, without inferring
the individual angles or redefining the simulator's success flags.
"""

from argparse import ArgumentParser
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
SHIFTS = {"joint-phase": ("Joint phase", "关节相位"), "harmonic": ("Harmonic", "谐波扰动")}
METHODS = {
    "frozen": ("Frozen JEPA", "冻结 JEPA"),
    "dense-replay": ("JEPA-TTT", "JEPA-TTT"),
    "full": ("Full + SIGReg", "全模型 + SIGReg"),
}
BINS = ("hit", "miss_lt_0.5", "miss_0.5_to_1", "miss_ge_1")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def evaluation(inputs, shift, method, run):
    original = ROOT / "results/additional/reacher" / shift
    if method == "frozen":
        return load(original / "frozen.json")["evaluations"][shift]
    if method == "dense-replay":
        result = load(original / f"run{run}/ttt.json")
        assert result["settings"]["shift"] == shift and result["run"] == run
    else:
        result = load(inputs / "formal/reacher" / shift / method / f"run{run}/result.json")
        c = result["config"]
        assert (c["task"], c["shift"], c["mode"], c["seed"]) == ("reacher", shift, method, run)
        assert result["complete"] and result["updates"] == 250
    assert [k["episode"] for k in result["checkpoints"]] == list(range(0, 501, 50))
    return result["checkpoints"][-1]["eval"]


def classify(row):
    score = row["score"]
    assert score == row["terminal_score"] and 0 < score <= 1
    # Guard the two necessary bounds implied by an infinity-norm tolerance.
    # The log also carries a true hit flag for the ambiguous interval.
    error = math.sqrt(-2 * math.log(score))
    assert 0 <= error <= math.pi + 1e-6
    if row["success"]:
        assert error < 0.05001
        label = BINS[0]
    else:
        assert row["steps"] == 50 and error >= 0.05 / math.sqrt(2) - 0.00001
        label = BINS[1] if error < 0.5 else BINS[2] if error < 1.0 else BINS[3]
    return error, label


def build(inputs):
    rows = []
    for shift in SHIFTS:
        folder = inputs / "formal/reacher" / shift / "full"
        files = [folder / f"run{i}/result.json" for i in range(3)]
        if not all(f.is_file() and load(f).get("complete") for f in files):
            continue
        for method in METHODS:
            for run in range(1 if method == "frozen" else 3):
                ev = evaluation(inputs, shift, method, run)
                episodes = ev["episodes"]
                assert [r["seed"] for r in episodes] == list(range(1000000, 1000100))
                assert abs(mean(r["score"] for r in episodes) - ev["mean"]) < 1e-7
                assert abs(mean(int(r["success"]) for r in episodes) - ev["success_rate"]) < 1e-7
                for r in episodes:
                    rms, label = classify(r)
                    rows.append(
                        dict(
                            shift=shift,
                            method=method,
                            run=run,
                            start=r["seed"],
                            score=r["score"],
                            strict_hit=int(r["success"]),
                            steps=r["steps"],
                            terminal_rms_rad=round(rms, 9),
                            group=label,
                        )
                    )
    return rows


def draw(rows, zh):
    tr = lambda en, cn: cn if zh else en
    shifts = [s for s in SHIFTS if any(r["shift"] == s for r in rows)]
    height = 202 + len(shifts) * 212
    title = tr("Reacher · Where did the joints finish?", "Reacher · 停下时，关节离目标还有多远？")
    palette = ["#007e76", "#8dd2c4", "#f5c180", "#c15b33"]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {height}" width="1120" height="{height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        '<desc id="desc">'
        + tr(
            "The original hit flag is retained. Only misses are split by angular error.",
            "保留模拟器的严格命中判定。只对未命中的轨迹按角度误差分组。",
        )
        + "</desc>",
        f'<rect width="1120" height="{height}" fill="#f8fbfc" rx="18"/>',
        '<g font-family="Arial, DejaVu Sans, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#163347">',
    ]

    def text(x, y, val, size=18, bold=500, align="start", color="#163347"):
        out.append(
            f'<text x="{x:.1f}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{align}" fill="{color}">{escape(str(val))}</text>'
        )

    text(32, 43, title, 27, 700)
    text(
        32,
        75,
        tr(
            "Episode 500 vs. frozen policy. Bar widths show the share of evaluations in each group.",
            "第 500 轮与冻结基线对照。色块宽度表示该组占全部评测的比例。",
        ),
        18,
    )
    legend = [
        tr("Strict hit", "严格命中"),
        tr("Miss · RMS < 0.5", "未命中 · RMS < 0.5"),
        tr("Miss · 0.5 ≤ RMS < 1", "未命中 · 0.5 ≤ RMS < 1"),
        tr("Miss · RMS ≥ 1 rad", "未命中 · RMS ≥ 1 弧度"),
    ]
    for x, c, l in zip([32, 230, 504, 833], palette, legend):
        out.append(f'<rect x="{x}" y="101" width="18" height="18" rx="3" fill="{c}"/>')
        text(x + 27, 117, l, 17, 600)
    for k, s in enumerate(shifts):
        y0 = 161 + k * 212
        text(32, y0, SHIFTS[s][int(zh)], 21, 700)
        for x, label in [(920, tr("Mean score", "平均分")), (1016, tr("Strict hit", "命中率"))]:
            text(x, y0, label, 17, 700, "middle")
        for j, m in enumerate(METHODS):
            ys = y0 + 36 + j * 48
            subset = [r for r in rows if r["shift"] == s and r["method"] == m]
            count = len(subset)
            assert count == (100 if m == "frozen" else 300)
            text(32, ys + 6, METHODS[m][int(zh)], 17, 600)
            x = 208.0
            for i, (label, c) in enumerate(zip(BINS, palette)):
                fraction = sum(r["group"] == label for r in subset) / count
                width = fraction * 632
                if width:
                    out.append(
                        f'<rect x="{x:.5f}" y="{ys - 16}" width="{width:.5f}" height="32" fill="{c}"><title>{escape(legend[i])} · {fraction:.1%}</title></rect>'
                    )
                    if width >= 65:
                        text(
                            x + width / 2,
                            ys + 6,
                            f"{fraction:.1%}",
                            16,
                            700,
                            "middle",
                            "#ffffff" if i in (0, 3) else "#143448",
                        )
                x += width
            assert abs(x - 840) < 1e-7
            text(920, ys + 7, f"{mean(r['score'] for r in subset):.3f}", 19, 600, "middle")
            text(
                1016,
                ys + 7,
                f"{mean(int(r['strict_hit']) for r in subset):.1%}",
                19,
                700,
                "middle",
                "#006b66",
            )
    text(
        32,
        height - 24,
        tr(
            "RMS is the root mean square of the two wrapped angle errors in radians. A hit requires both to be below 0.05 rad in magnitude.",
            "RMS 为两个关节角误差的均方根，单位为弧度。两个关节的角度误差绝对值都小于 0.05 弧度才算命中。",
        ),
        15,
    )
    return "\n".join(out + ["</g></svg>", ""])


def section(table, zh):
    if not table.is_file():
        return []
    tr = lambda en, cn: cn if zh else en
    with table.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    lines = [
        tr(
            "## Reacher · Does higher average reward mean more hits?",
            "## Reacher · 平均得分更高，命中率也会更高吗？",
        ),
        "",
        tr(
            "![Terminal angular error and strict hits](../../docs/media/v2-reacher-en.svg)",
            "![关节终点误差与严格命中率](../../docs/media/v2-reacher-zh.svg)",
        ),
        "",
        tr(
            "In [Reacher](../../experiments/reacher/reacher_task.py), the mean score rewards moving closer to the target. A hit requires each wrapped angle to be within 0.05 radians of zero. We recover the root mean square error for each trial from its terminal score s using √(−2 ln s). The hit flag comes directly from the simulator. The 0.5 and 1 radian cutoffs only group misses in this figure.",
            "[Reacher](../../experiments/reacher/reacher_task.py) 的得分会随角度误差变小而升高。命中要求两个关节的角度误差绝对值都小于 0.05 弧度。我们对每条轨迹的终点得分 s 分别计算 √(−2 ln s)，得到两个关节角误差的均方根。是否命中直接读取模拟器记录。图中的 0.5 和 1 弧度只用于给未命中样本分组。",
        ),
        "",
        tr(
            "| Shift | Both hit | JEPA-TTT only | Full only | Neither hit | Median RMS, JEPA-TTT → full (rad) |",
            "| 扰动 | 都命中 | 仅 JEPA-TTT 命中 | 仅全模型命中 | 都未命中 | 误差中位数，JEPA-TTT → 全模型（弧度） |",
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, names in SHIFTS.items():
        a, b = [
            {(r["run"], r["start"]): r for r in rows if r["shift"] == s and r["method"] == m}
            for m in ["dense-replay", "full"]
        ]
        if not a:
            continue
        assert len(a) == 300 and a.keys() == b.keys()
        pairs = [(int(a[k]["strict_hit"]), int(b[k]["strict_hit"])) for k in a]
        counts = [pairs.count(p) for p in ((1, 1), (1, 0), (0, 1), (0, 0))]
        assert sum(counts) == 300
        med = [median(float(v["terminal_rms_rad"]) for v in group.values()) for group in (a, b)]
        lines.append(
            f"| {names[int(zh)]} | "
            + " | ".join(map(str, counts))
            + f" | {med[0]:.3f} → {med[1]:.3f} |"
        )
    lines += [
        "",
        tr(
            "The table pairs three deployments on the same 100 starts per shift. These 300 pairs share 100 distinct start IDs. The figure also includes one frozen evaluation per start. [Per-trial scores and error bins](tables/reacher-errors.csv)",
            "表格按部署种子和起点逐一配对。每种扰动有 100 个不同的起点，三次部署共 300 对。图中冻结模型每个起点只评估一次。[逐条得分与误差分组](tables/reacher-errors.csv)",
        ),
        "",
    ]
    return lines


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    ap.add_argument("--out", type=Path, default=ROOT)
    args = ap.parse_args()
    rows = build(args.inputs)
    if rows:
        table = args.out / "results/v2/tables/reacher-errors.csv"
        table.parent.mkdir(exist_ok=True, parents=True)
        with table.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        for zh in (False, True):
            dest = args.out / "docs/media" / ("v2-reacher-zh.svg" if zh else "v2-reacher-en.svg")
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_text(draw(rows, zh), encoding="utf8")
        print(f"Verified {len(rows)} individual Reacher evaluations.")
