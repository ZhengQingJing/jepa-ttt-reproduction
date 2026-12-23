"""Build bilingual reports for completed 500-episode and episodic controls."""

from argparse import ArgumentParser
import json
from pathlib import Path

from benchmark_index import SHIFTS, read

ROOT = Path(__file__).resolve().parents[1]

CONTROLS = [
    ("dense-replay", "JEPA-TTT", "JEPA-TTT"),
    ("action-only", "Action encoder", "动作编码器"),
    ("correction", "Action correction", "动作补偿"),
    ("full", "Full model + SIGReg", "全模型 + SIGReg"),
    ("sparse-replay", "Sparse replay", "稀疏回放"),
    ("ada-retained", "Retained AdaJEPA", "跨轮保留的 AdaJEPA"),
    ("sparse", "Sparse stream", "稀疏流"),
    ("matched-sparse", "Matched sparse stream", "等预算稀疏流"),
    ("dense", "Dense stream", "密集流"),
    ("persistent", "Keep state", "跨轮保留"),
    ("reset", "Reset state", "逐轮重置"),
]


def collect(tables):
    cells = {}
    for file in ("archive", "formal", "formal-ppo", "ppo-fixed"):
        for r in read(tables / (file + ".csv")):
            if (r["n"], r["seeds"]) != ("3", "0,1,2"):
                continue
            key = r["task"], r["shift"], "fixed" if file == "ppo-fixed" else r["method"]
            assert key not in cells
            cells[key] = r
    return cells


def ppo_identity(folder, task, shift):
    records = [
        json.loads((folder / task / shift / f"run{n}/result.json").read_text()) for n in range(3)
    ]
    assert [r["seed"] for r in records] == [0, 1, 2]
    assert all(
        r["source"]["sha"] == r["initial_sha"]
        and r["episodes"] == 500
        and r["task"] == task
        and r["shift"] == shift
        for r in records
    )
    assert len({r["initial_sha"] for r in records}) == 1
    steps = {r["source"]["steps"] for r in records}
    assert len(steps) == 1
    return steps.pop(), records[0]["initial_sha"]


def make(args, zh):
    cells = collect(args.tables)

    def tr(en, cn):
        return cn if zh else en

    def val(row, field="auc"):
        return f"{float(row[field]):.3f}" if row else "—"

    def pm(r):
        return f"{val(r, 'best')} ± {float(r['best_sd']):.3f}" if r else "—"

    def diff(a, b, field="auc"):
        return f"{float(a[field]) - float(b[field]):+.3f}" if a and b else "—"

    lines = [
        tr("# What changes the result?", "# 哪些设置会改变实验结果？"),
        "",
        tr(
            "[简体中文](controls.zh-CN.md) · [Main benchmark](benchmarks.md) · [Short tests](short.md) · [Training protocols](../../experiments/v2/)",
            "[English](controls.md) · [主基线](benchmarks.zh-CN.md) · [短预算对照](short.zh-CN.md) · [实验方法](../../experiments/v2/)",
        ),
        "",
        tr(
            "Each value below requires deployment seeds 0, 1 and 2. A dash indicates missing three-run coverage. This page keeps the interaction horizon fixed within each comparison.",
            "下表只列已完成种子 0、1、2 的结果。横线表示尚未收齐。每个对照内部保持相同的交互时长。",
        ),
        "",
        tr("## Which parts of the model change?", "## 允许哪些模块学习？"),
        "",
        tr(
            "Each deployment lasts 500 episodes and uses 100 fixed evaluation starts per checkpoint. AUC measures the average score throughout adaptation. JEPA-TTT, action-encoder adaptation, action correction, full-model adaptation and sparse replay match optimizer steps and batch sizes within a shift. Other controls use different budgets or retention rules.",
            "每组持续部署 500 轮，各评测点使用同样的 100 个起点。AUC 反映整个适应过程的平均表现。JEPA-TTT、只训动作编码器、动作补偿、全模型和稀疏回放在同一任务内保持相同的更新次数与批量。其余方法的更新次数或保留规则有所不同。",
        ),
        "",
        tr(
            "| Shift | Update rule | Updates | Best ± SD | AUC | Final | Final hits |",
            "| 扰动 | 更新方式 | 次数 | 最高分 ± 标准差 | AUC | 最终得分 | 最终命中率 |",
        ),
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for t, h, en, cn in SHIFTS:
        rows = [(k, a, b, cells[t, h, k]) for k, a, b in CONTROLS if (t, h, k) in cells]
        if len(rows) < 2:
            continue
        for k, a, b, r in rows:
            assert int(r["episodes"]) == 500
            if k in [item[0] for item in CONTROLS[:5]]:
                assert float(r["updates_mean"]) == float(
                    cells[t, h, "dense-replay"]["updates_mean"]
                )
            lines.append(
                f"| {tr(en, cn)} | {tr(a, b)} | {float(r['updates_mean']):,.0f} | {pm(r)} | {val(r)} | {val(r, 'final')} | {float(r['hit_final']):.1%} |"
            )
    lines += [
        "",
        tr(
            "Only shifts with at least one completed control are listed. The persistence pair uses within-episode batches of eight. The retained AdaJEPA variant updates after each completed action block. The [archived controls](tables/archive.csv) and [new runs](tables/formal.csv) provide the individual protocols.",
            "只列出至少有一种完整对照的扰动。保留与重置这组实验每批使用轮内的 8 个样本。跨轮保留的 AdaJEPA 每执行一个完整动作块就更新一次。数据见[原有实验](tables/archive.csv)及[新增记录](tables/formal.csv)。",
        ),
        "",
        tr("## Should AdaJEPA update the visual projection?", "## AdaJEPA 要不要更新视觉投影层？"),
        "",
        tr(
            "Both variants update the last prediction block and normalization. The trainable variant also changes the visual projection. Each of the three runs averages 100 trials, resetting the model at the start of each trial. The difference is trainable minus fixed.",
            "两组都会更新预测器末端的模块和归一化层。可训练组还会更新视觉投影层。每次运行平均 100 次试验，每次试验前恢复离线权重，共三次运行。差值为可训练组减去固定组。",
        ),
        "",
        tr(
            "| Shift | Trainable ± SD | Fixed ± SD | Difference |",
            "| 扰动 | 可训练 ± 标准差 | 固定 ± 标准差 | 差值 |",
        ),
        "|---|---:|---:|---:|",
    ]
    for t, h, en, cn in SHIFTS:
        a, b = [cells.get((t, h, k)) for k in ("ada-trainable", "ada-frozen")]
        assert all(int(v["episodes"]) == 100 for v in [a, b] if v)
        lines.append(f"| {tr(en, cn)} | {pm(a)} | {pm(b)} | {diff(a, b, 'best')} |")
    lines += [
        "",
        tr("## Does PPO checkpoint selection matter?", "## PPO 离线权重的选择有多大影响？"),
        "",
        tr(
            "The primary comparison uses the highest source validation score. The sensitivity check uses the closest available checkpoint to the training step reported in the paper. We average each curve across the same three deployment seeds. The rightmost column is the fixed-step AUC minus validation-selected AUC.",
            "主对照按原环境验证集最高分选权重，敏感性实验选最接近论文所报训练步数的检查点。两组都用相同的三个部署种子。最右列为固定步数的 AUC 减去按验证集选模的 AUC。",
        ),
        "",
        tr(
            "| Shift | Validation step | Fixed step | Validation AUC | Fixed AUC | Change |",
            "| 扰动 | 验证集选中步数 | 固定步数 | 验证选模 AUC | 固定步数 AUC | 变化 |",
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    same = []
    for t, h, en, cn in SHIFTS:
        rows = []
        for suite, k in [("formal-ppo", "ppo-ttt"), ("ppo-fixed", "fixed")]:
            item = cells.get((t, h, k))
            info = ppo_identity(args.inputs / suite, t, h) if item else None
            rows.append((item, info))
        (a, sa), (b, sb) = rows

        def step(s):
            return f"{s[0]:,}" if s else "—"

        if sa and sb and sa[1] == sb[1]:
            assert sa[0] == sb[0]
            same.append(tr(en, cn))
        lines.append(
            f"| {tr(en, cn)} | {step(sa)} | {step(sb)} | {val(a)} | {val(b)} | {diff(b, a)} |"
        )
    if same:
        lines.extend(
            [
                "",
                tr(
                    "Both selection rules chose the same weight digest for "
                    + ", ".join(same)
                    + ". These rows repeat the same initialization and provide no independent evidence about checkpoint choice.",
                    "在"
                    + "、".join(same)
                    + "中，两种选模规则选中了完全相同的权重。两组复用同一初始化，不能作为选模方法差异的独立证据。",
                ),
            ]
        )
    lines += [
        "",
        tr(
            "[Validation traces](records/source/ppo/) · [Selected PPO](tables/formal-ppo.csv) · [Fixed PPO](tables/ppo-fixed.csv) · [Paired uncertainty](tables/paired-deltas.csv)",
            "[验证过程](records/source/ppo/) · [验证选模](tables/formal-ppo.csv) · [固定步数](tables/ppo-fixed.csv) · [配对区间](tables/paired-deltas.csv)",
        ),
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    ap.add_argument("--tables", type=Path, default=ROOT / "results/v2/tables")
    ap.add_argument("--out", type=Path, default=ROOT / "results/v2")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for zh in [False, True]:
        (args.out / ("controls.zh-CN.md" if zh else "controls.md")).write_text(
            make(args, zh), encoding="utf8"
        )
