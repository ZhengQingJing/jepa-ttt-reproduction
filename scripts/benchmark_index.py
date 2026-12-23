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


def read(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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
            "[简体中文](benchmarks.zh-CN.md) · [Method notes](README.md) · [Raw records](records/)",
            "[English](benchmarks.md) · [实验说明](README.zh-CN.md) · [原始记录](records/)",
        ),
        "",
        tr(
            "All values are measured in this reproduction. A dash means the public records do not yet contain three completed runs for that comparison. The frozen reference is evaluated once. The [paper](https://arxiv.org/html/2610.00722v2#S10) reports a separate set of experiments.",
            "下列均为本仓库的实测值。破折号表示公开数据中尚未收齐对应实验的三个种子，冻结基线只评估一次。[原论文](https://arxiv.org/html/2610.00722v2#S10)的结果另列。",
        ),
        "",
        tr(
            "Use the same 100 evaluation starts at every checkpoint. PPO-TTT and FOWM receive true rewards. The goal-image-free AdaJEPA comparison restarts from source weights for each of 100 trials per run. Its episode average appears in both score tables. PushT uses peak coverage and the other tasks use terminal scores.",
            "每个评测点使用相同的 100 个留出起点。PPO-TTT 和 FOWM 能获得真实奖励。逐轮 AdaJEPA 每个种子单独做 100 次试验，每次开始前恢复源权重，得分和 AUC 都用试验均值。PushT 使用峰值覆盖率，其他任务使用终点得分。",
        ),
        "",
    ]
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
                val = f"{value:.1%}" if field == "hit_final" else f"{value:.3f}"
                row.append(f"[{val}]({link})")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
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
