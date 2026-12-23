"""Create an English or Chinese index from complete, matched benchmark cells."""

from pathlib import Path
from argparse import ArgumentParser
import csv

ROOT = Path(__file__).resolve().parents[1]
SHIFTS = [
    ("two", "grid", "Two-Room · Grid rotation", "Two-Room · 网格旋转"),
    ("two", "wave", "Two-Room · Spatial wave", "Two-Room · 空间波动"),
    ("reacher", "joint-phase", "Reacher · Joint phase", "Reacher · 关节相位"),
    ("reacher", "harmonic", "Reacher · Harmonic", "Reacher · 谐波扰动"),
    ("cube", "quadratic", "Cube · Quadratic", "Cube · 二次串扰"),
    ("cube", "delayed", "Cube · Delayed", "Cube · 循环延迟"),
    ("pusht", "action", "PushT · Action rotation", "PushT · 动作旋转"),
    ("pusht", "contact", "PushT · Contact rotation", "PushT · 接触旋转"),
]
POLICIES = [
    ("frozen", "Frozen JEPA"),
    ("ppo-ttt", "PPO-TTT"),
    ("ada-trainable", "AdaJEPA"),
    ("fowm", "FOWM"),
    ("dense-replay", "JEPA-TTT"),
]


# Numerical means only. JEPA-TTT v2 Appendix Tables 4 and 12 (FOWM).
# Values follow POLICIES order, first the best score, then AUC.
PAPER = {
    "grid": ((0.211, 0.456, 0.203, 0.753, 0.799), (0.211, 0.426, 0.203, 0.552, 0.725)),
    "wave": ((0.557, 0.554, 0.579, 0.797, 0.799), (0.557, 0.421, 0.579, 0.717, 0.728)),
    "joint-phase": ((0.367, 0.336, 0.426, 0.438, 0.758), (0.367, 0.332, 0.426, 0.417, 0.619)),
    "harmonic": ((0.369, 0.379, 0.418, 0.433, 0.688), (0.369, 0.377, 0.418, 0.413, 0.518)),
    "quadratic": ((0.257, 0.212, 0.271, 0.610, 0.628), (0.257, 0.199, 0.271, 0.551, 0.530)),
    "delayed": ((0.172, 0.162, 0.173, 0.349, 0.643), (0.172, 0.151, 0.173, 0.273, 0.513)),
    "action": ((0.080, 0.119, 0.121, 0.324, 0.490), (0.080, 0.110, 0.121, 0.221, 0.378)),
    "contact": ((0.127, 0.237, 0.186, 0.215, 0.619), (0.127, 0.219, 0.186, 0.180, 0.555)),
}


def comparison(cells, zh):
    def tr(en, cn):
        return cn if zh else en

    lines = [
        tr("## How close are the results to the paper?", "## 复现和论文相差多少？"),
        "",
        tr(
            "The averages use only shifts with a complete result in this checkout, weighted equally. Read each row against its own paper reference. MAE averages the absolute differences per shift. It can remain large when differences of opposite signs cancel.",
            "每种方法只取已完成的扰动，对本仓库数据和论文数据按相同的扰动等权平均。可用扰动数不同的行不宜直接排名。MAE 先求各扰动的绝对差，再取平均，避免正负偏差相互抵消。",
        ),
        "",
        tr(
            "| Method | Shifts | Best, ours | Best, paper | Best MAE | AUC, ours | AUC, paper | AUC MAE |",
            "| 方法 | 扰动数 | 最高分均值 | 论文均值 | 最高分 MAE | AUC 均值 | 论文均值 | AUC MAE |",
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, (method, label) in enumerate(POLICIES):
        keys = [(t, h, method) for t, h, *_ in SHIFTS if (t, h, method) in cells]
        if not keys:
            continue
        row = [label, f"{len(keys)}/8"]
        for j, field in enumerate(("best", "auc")):
            ours = [float(cells[k][0][field]) for k in keys]
            reference = [PAPER[k[1]][j][i] for k in keys]
            gap = [abs(a - b) for a, b in zip(ours, reference)]
            row.extend(f"{sum(x) / len(x):.3f}" for x in [ours, reference, gap])
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(
        [
            "",
            tr(
                "The references use rounded per-shift means from [Table 4](https://arxiv.org/html/2610.00722v2#S10) and [Table 12](https://arxiv.org/html/2610.00722v2#S14.SS2) for FOWM. Table 12 also reports a separate JEPA-TTT run series. The JEPA-TTT row above uses Table 4 consistently. The [PushT audit](../pusht-diagnostics/) examines the largest JEPA-TTT discrepancy.",
                "这里使用[论文表 4](https://arxiv.org/html/2610.00722v2#S10)各项公开均值，FOWM 使用[表 12](https://arxiv.org/html/2610.00722v2#S14.SS2)。表 12 还有另一组 JEPA-TTT 数值，本页的 JEPA-TTT 始终与表 4 对照。JEPA-TTT 最大的差距见 [PushT 诊断](../pusht-diagnostics/)。",
            ),
            "",
        ]
    )
    return lines


def read(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def gain_table(cells, tables, zh):
    """Separate a pre-existing advantage from change during deployment."""
    tr = lambda a, b: b if zh else a
    pairs = {
        (r["task"], r["shift"], r["contrast"], r["metric"]): r
        for r in read(tables / "paired-deltas.csv")
    }
    if not pairs:
        return []
    lines = [
        tr(
            "## How much of the final difference was already present?",
            "## 终点分差中，多少在部署前就已存在？",
        ),
        "",
        tr(
            "Each difference is JEPA-TTT minus the named baseline. Subtracting the initial gap from the final gap compares the amount gained during 500 episodes. Positive values mean JEPA-TTT gained more. This is a descriptive change score. Offline training, reward access and action selection still differ.",
            "每个分差都用 JEPA-TTT 减去表中的对照方法。用第 500 轮分差减去第 0 轮分差，就得到两者在部署期间的提升量之差。正值表示 JEPA-TTT 得分提高得更多。离线训练、奖励权限和动作选择仍有差别，因此这项差值只用于描述变化。",
        ),
        "",
        tr(
            "| Shift | Baseline | Initial gap | Final gap | Difference in gains | 95% interval for gains |",
            "| 扰动 | 对照方法 | 第 0 轮分差 | 第 500 轮分差 | 提升量之差 | 提升量差的 95% 区间 |",
        ),
        "|---|---|---:|---:|---:|---:|",
    ]
    for t, h, en, cn in SHIFTS:
        for key, label, match in [
            ("ppo-ttt", "PPO-TTT", "ttt-vs-ppo"),
            ("fowm", "FOWM", "ttt-vs-fowm"),
        ]:
            if (t, h, key) not in cells:
                continue
            a = cells[t, h, "dense-replay"][0]
            b = cells[t, h, key][0]
            first, last = [float(a[k]) - float(b[k]) for k in ["initial", "final"]]
            for k, v in [("initial", first), ("score", last), ("gain", last - first)]:
                row = pairs[t, h, match, k]
                assert int(row["eligible_states"]) == 100 and int(row["state_groups"]) == 3
                assert abs(float(row["mean_delta"]) - v) < 1e-7
            lo, hi = float(row["conditional_lo"]), float(row["conditional_hi"])
            lines.append(
                f"| {tr(en, cn)} | {label} | {first:+.3f} | {last:+.3f} | {last - first:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"
            )
    lines.extend(
        [
            "",
            tr(
                "The intervals resample the 100 paired starts 10,000 times after averaging across three deployments. They condition on the fitted models. Gaps use unrounded scores. Episodic AdaJEPA has no 500-episode change. [Paired estimates](tables/paired-deltas.csv)",
                "每个起点先跨三次部署取平均，再对 100 个配对起点做 10,000 次重采样。区间只反映给定权重下的起点波动。分差在四舍五入之前计算。逐轮 AdaJEPA 没有 500 轮的连续变化量。[逐项配对统计](tables/paired-deltas.csv)",
            ),
            "",
        ]
    )
    return lines


def index(tables, zh):
    def tr(a, b):
        return b if zh else a

    cells = {}
    for key in ("archive", "formal", "formal-fowm", "formal-ppo"):
        for row in read(tables / (key + ".csv")):
            ident = (row["task"], row["shift"], row["method"])
            if row["method"] == "frozen":
                assert row["n"] == "1"
            elif row["n"] != "3" or row["seeds"] != "0,1,2":
                continue
            if row["method"] in ("ada-trainable", "ada-frozen"):
                assert row["episodes"] == "100"
            elif row["method"] != "frozen":
                assert row["episodes"] == "500"
            if ident in cells:
                raise ValueError("Duplicate comparison " + str(ident))
            cells[ident] = (row, key)
    names = [tr(e, c) for t, s, e, c in SHIFTS]
    lines = [
        tr("# Planning under eight dynamics shifts", "# 八种动力学变化下的规划表现"),
        "",
        tr(
            "[简体中文](benchmarks.zh-CN.md) · [Method notes](README.md) · [Ablations](controls.md) · [Paired starts](starts.md) · [Raw records](records/)",
            "[English](benchmarks.md) · [实验说明](README.zh-CN.md) · [消融表](controls.zh-CN.md) · [起点配对](starts.zh-CN.md) · [原始记录](records/)",
        ),
        "",
        tr(
            "Independent reproduction by [@ZhengQingJing](https://github.com/ZhengQingJing). The four methods in [Table 4](https://arxiv.org/html/2610.00722v2#S10) and FOWM from [Table 12](https://arxiv.org/html/2610.00722v2#S14.SS2) use measurements from this repository. The frozen reference is evaluated once. Each adaptive controller has three runs per shift.",
            "本页为 [@ZhengQingJing](https://github.com/ZhengQingJing) 的独立复现结果。这里把[论文表 4](https://arxiv.org/html/2610.00722v2#S10)的四种方法和[表 12](https://arxiv.org/html/2610.00722v2#S14.SS2)的 FOWM 放在一起，全部使用本仓库实测值。每个扰动对冻结模型评测一次，各适应方法独立运行三次。",
        ),
        "",
        tr(
            "Use the same 100 evaluation starts at every checkpoint. PPO-TTT and FOWM receive true rewards. The goal-image-free AdaJEPA comparison restarts from source weights for each of 100 trials per run. Its episode average appears in both score tables. PushT uses peak coverage and the other tasks use terminal scores.",
            "每个评测点使用相同的 100 个留出起点。PPO-TTT 和 FOWM 能获得真实奖励。逐轮 AdaJEPA 每个种子单独做 100 次试验，每次开始前恢复源权重，得分和 AUC 都用试验均值。PushT 使用峰值覆盖率，其他任务使用终点得分。",
        ),
        "",
    ]
    lines += [
        "![Held-out scores](../../docs/media/v2-overview-" + ("zh" if zh else "en") + ".svg)",
        "",
    ]
    if all((t, h, k) in cells for t, h, *_ in SHIFTS for k, _ in POLICIES):
        lines += [
            tr("## Averages across eight shifts", "## 八种扰动的平均表现"),
            "",
            tr(
                "| Controller | Mean peak | Mean AUC | Highest peak | Highest AUC |",
                "| 控制器 | 最高分均值 | AUC 均值 | 最高分排第一 | AUC 排第一 |",
            ),
            "|---|---:|---:|---:|---:|",
        ]
        for key, name in POLICIES:
            means = []
            counts = []
            for field in ["best", "auc"]:
                vals = [float(cells[t, h, key][0][field]) for t, h, *_ in SHIFTS]
                means.append(f"{sum(vals) / len(vals):.3f}")
                wins = sum(
                    val == max(float(cells[t, h, k][0][field]) for k, _ in POLICIES)
                    for val, (t, h, *_) in zip(vals, SHIFTS)
                )
                counts.append(f"{wins}/8")
            lines.append("| " + " | ".join([name, *means, *counts]) + " |")
        note = tr(
            "All shifts count equally. Ranks compare unrounded means without significance testing.",
            "每种扰动权重相同。排名按未舍入均值计算，不能据此判断统计显著性。",
        )
        for pair in read(tables / "paired-deltas.csv"):
            if (pair["task"], pair["shift"], pair["contrast"], pair["metric"]) == (
                "pusht",
                "action",
                "ttt-vs-fowm",
                "auc",
            ):
                delta, lo, hi = [
                    float(pair[k]) for k in ("mean_delta", "conditional_lo", "conditional_hi")
                ]
                note += tr(
                    f" On PushT action rotation, the AUC difference between JEPA-TTT and FOWM is {delta:+.5f}, with a 95% paired interval of [{lo:+.5f}, {hi:+.5f}] over starts.",
                    f"PushT 动作旋转下，JEPA-TTT 减去 FOWM 的 AUC 为 {delta:+.5f}，按起点配对的 95% 区间为 [{lo:+.5f}, {hi:+.5f}]。",
                )
        lines.extend(["", note, ""])
    for field, title in [
        ("best", tr("Best mean score after deployment", "部署后的最高平均分")),
        ("auc", tr("Normalized score AUC", "归一化得分 AUC")),
        ("final", tr("Score at episode 500", "第 500 轮得分")),
        ("hit_final", tr("Goal hits at episode 500", "第 500 轮命中率")),
    ]:
        lines.extend(["## " + title, ""])
        if field == "best":
            lines += [
                tr(
                    "For each adaptive method, take the maximum of the mean curve at episodes 50–500. Its initial score is excluded. Click a number for the corresponding evaluations.",
                    "持续适应方法以第 50 至 500 轮之间的最高均值计分，排除初始得分。点击表内数值可查看评测记录。",
                ),
                "",
            ]
        if field == "final":
            lines += [
                tr(
                    "The two endpoint tables exclude episodic AdaJEPA, which has no episode-500 checkpoint. Frozen JEPA supplies the fixed reference.",
                    "逐轮 AdaJEPA 不产生第 500 轮权重，下方两张表只列持续训练方法和冻结参照。",
                ),
                "",
            ]
        policies = [
            (mode, name)
            for mode, name in POLICIES
            if field in ("best", "auc") or mode != "ada-trainable"
        ]
        lines.append(
            "| " + tr("Task", "任务") + " | " + " | ".join([name for _, name in policies]) + " |"
        )
        lines.append("|---|" + "---:|" * len(policies))
        for name, (task, shift, _, _) in zip(names, SHIFTS):
            row = [name]
            for method, _ in policies:
                cell = cells.get((task, shift, method))
                if not cell:
                    row.append("—")
                    continue
                item, key = cell
                if key == "archive":
                    if method == "ada-trainable":
                        link = f"../additional/episodic-baseline/{shift}/trainable/"
                    else:
                        link = (
                            f"../two-room-{shift}/"
                            if task == "two"
                            else f"../additional/{task}/{shift}/"
                        )
                else:
                    link = f"records/{key}/{task}/{shift}/"
                    if key != "formal-ppo":
                        link += method + "/"
                value = float(item[field])
                decimals = 4 if shift == "action" and field == "auc" else 3
                val = f"{value:.1%}" if field == "hit_final" else f"{value:.{decimals}f}"
                row.append(f"[{val}]({link})")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.extend(gain_table(cells, tables, zh))
    lines.extend(comparison(cells, zh))
    lines.append(
        tr(
            "The [tables](tables/) give sample standard deviations and selected checkpoints. The fixed-step PPO sensitivity study and the bounded-target intervention are reported separately in [the companion notes](README.md).",
            "查看[汇总表](tables/)中的样本标准差和选中轮次。PPO 固定步数选模与 PushT 目标限幅均在[实验说明](README.zh-CN.md)中单独列出。",
        )
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--tables", type=Path, default=ROOT / "results/v2/tables")
    ap.add_argument("--output", type=Path, default=ROOT / "results/v2")
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for zh in (False, True):
        path = args.output / ("benchmarks.zh-CN.md" if zh else "benchmarks.md")
        path.write_text(index(args.tables, zh), encoding="utf-8")
