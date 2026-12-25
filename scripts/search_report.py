"""Generate the CEM budget analysis from independently audited protocols."""

from argparse import ArgumentParser
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "frozen": ("Frozen JEPA", "冻结 JEPA"),
    "action-only": ("Action encoder · 16", "动作编码器 · 16 轮"),
    "correction": ("Action correction · 16", "动作补偿 · 16 轮"),
    "dense-replay": ("JEPA-TTT · 16", "JEPA-TTT · 16 轮"),
    "repeat-500": ("JEPA-TTT · 500¹", "JEPA-TTT · 500 轮¹"),
    "archive-500": ("JEPA-TTT · 500", "JEPA-TTT · 500 轮"),
}


def read(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def collection_table(folder, zh):
    """Read all four cells of each comparison as matched score means."""
    file = folder / "collection-effect.csv"
    if not file.exists():
        return []
    tr = lambda en, cn: cn if zh else en
    lines = [
        tr(
            "## Does more search help while collecting training experience?",
            "## 采集训练经验时，多搜一些方案有用吗？",
        ),
        "",
        tr(
            "We changed the search budget at two points. During 16 episodes the planner chose the actions that generated training experience. After eight updates we froze the weights and evaluated both planners on each of 100 starts. All settings used three deployment seeds and the same training starts. Actions and resulting images could differ.",
            "同样部署 16 轮，同样更新 8 次，规划器先负责选择动作、收集训练经验。随后冻结权重，分别用小搜索和大搜索在 100 个起点上评测。三次部署的起点按种子配对，执行的动作与看到的画面可以不同。",
        ),
        "",
        tr(
            "The first label is the collection budget and the second is the evaluation budget. Small uses 32 candidates for 3 iterations. Large uses 256 for 6. Both keep the top eighth. The last column compares the two collectors under the same large evaluation budget.",
            "箭头左侧是采集预算，右侧是评测预算。小搜索每轮采样 32 个候选，迭代 3 轮。大搜索采样 256 个，迭代 6 轮。两边都保留前八分之一。最后一列在大搜索评测下，用大搜索采集的得分减去小搜索采集的得分。",
        ),
        "",
        tr(
            "| Task | Method | Small → small | Small → large | Large → small | Large → large | Collection gap [95% interval] |",
            "| 任务 | 方法 | 小 → 小 | 小 → 大 | 大 → 小 | 大 → 大 | 采集差值 [95% 区间] |",
        ),
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "dense-replay": "JEPA-TTT",
        "action-only": tr("Action encoder", "动作编码器"),
        "correction": tr("Action correction", "动作补偿"),
    }
    tasks = {"two": tr("Two-Room grid", "网格旋转"), "cube": tr("Cube quadratic", "Cube 二次串扰")}
    for row in read(file):
        values = " | ".join(
            f"{float(row['score_' + budget]):.4f}" for budget in ("ss", "sl", "ls", "ll")
        )
        key = "score_collect_large_eval"
        delta = float(row[key])
        lo, hi = float(row[key + "_lo"]), float(row[key + "_hi"])
        path = f"records/collection-budget/{row['task']}/{row['shift']}/{row['method']}/"
        lines.append(
            f"| {tasks[row['task']]} | [{labels[row['method']]}]({path}) | {values} | {delta:+.4f} [{lo:+.4f}, {hi:+.4f}] |"
        )
    lines += [
        "",
        tr(
            "Each cell is a mean terminal score. We use all 100 standard starts including the original eight. These exploratory intervals resample starts 10,000 times after averaging the three paired differences per start. They hold the trained weights fixed. Each row compares early adaptation under two collection policies and leaves the update count unchanged.",
            "表内为平均终点得分，使用全部 100 个标准起点，包含最初筛查的 8 个。每个起点先对三组配对差值取均值，再按起点有放回重采样 10,000 次。区间只描述已有权重下的起点差异。这项探索性对照只测适应早期，两种采集策略的更新次数相同。",
        ),
        "",
        tr(
            "The [full table](tables/collection-effect.csv) also reports goal hits, per-seed differences and the interaction between collection and evaluation budgets. [Small-budget collection](records/paired/) · [Additional evaluations](records/search-budget/) · [Large-budget collection](records/collection-budget/)",
            "[完整表](tables/collection-effect.csv)另列命中率、各个种子的差值和两个预算之间的交互效应。[小搜索采集](records/paired/) · [补充评测](records/search-budget/) · [大搜索采集](records/collection-budget/)",
        ),
        "",
    ]
    return lines


def note(inputs, zh):
    tr = lambda en, cn: cn if zh else en
    label = lambda m: LABELS[m][int(zh)]
    op = [r for r in read(inputs / "open-plans.csv") if r["split"] == "additional"]
    assert len(op) == 5 and all(int(r["starts"]) == 92 for r in op)
    op = {r["method"]: r for r in op}

    def delta(r, metric):
        return f"{float(r[metric + '_delta']):+.3f}"

    def ci(r, m):
        return f"[{float(r[m + '_lo']):+.3f}, {float(r[m + '_hi']):+.3f}]"

    def comparison(r, m):
        return f"{float(r[m + '_small']):.3f} → {float(r[m + '_large']):.3f}"

    lines = [
        tr("# When does more search help?", "# 搜索得更充分，动作就更好吗？"),
        "",
        tr(
            "[简体中文](search.zh-CN.md) · [Simulator replays](records/search-open/) · [Audit](tables/open-plans.csv) · [Benchmark](benchmarks.md)",
            "[English](search.md) · [模拟器逐条记录](records/search-open/) · [复算表](tables/open-plans.csv) · [主基线](benchmarks.zh-CN.md)",
        ),
        "",
        tr(
            "We change only the search settings at evaluation. The larger planner draws 256 candidates, retains 32 and runs six iterations. The smaller planner draws 32, retains four and runs three iterations. Both use the same checkpoint, start, random seed and 25-step horizon. Their candidate sets can differ.",
            "固定权重、起点、随机种子和 25 步规划时域，只在评测时改变搜索配置。小规模 CEM 每轮采样 32 个候选，保留 4 个，迭代 3 轮。大规模 CEM 采样 256 个，保留 32 个，迭代 6 轮。两组会产生不同的候选。",
        ),
        "",
        tr(
            "The first eight starts suggested an effect. The tables below use the other 92 of the standard 100 starts. These separate the follow-up from the pilot. They belong to the same evaluation suite and have appeared in earlier benchmark results.",
            "最初 8 个起点提示可能有差异。下表只统计标准评测集剩余的 92 个起点。这 92 个起点未用于这次小样本筛查，之前的主实验已经用过它们。",
        ),
        "",
        tr(
            "## Cube · replay the first plan without replanning",
            "## Cube 二次串扰 · 一次走完第一段计划",
        ),
        "",
        "![Cube · same initial image, two planners, two checkpoints](../../docs/media/v2-cube-search.webp)",
        "",
        tr(
            "The orange curve shows forecast return. Teal shows the accumulating simulator return. The four panels start with the same image. To choose a representative example, we minimize the sum of absolute standardized distances from the 92-start means for the eight return values and four changes. Start 1,000,077 is closest. We apply no success filter.",
            "橙线是预测回报，绿线是模拟器执行时累计的回报。四幅图的初始画面一致。把八个回报值和四个变化量分别标准化，选取与 92 个起点平均表现的绝对距离之和最小的样例，得到起点 1000077。选取过程不要求成功。",
        ),
        "",
        tr(
            "The task is to hover above the cube. We execute each selected sequence without feedback for up to 25 steps. At each five-step boundary, the simulator provides the true task score. After success, the terminal score is held. The metric is the sum of these scores weighted by 0.99¹ through 0.99⁵.",
            "任务是将机械臂末端移到方块上方。把选定的指令序列连续执行最多 25 步，每 5 步记录一次真实任务分数。提前成功后保持终点分数。五次分数分别乘 0.99¹ 至 0.99⁵，再求和。",
        ),
        "",
        tr(
            "| Checkpoint | Predicted, small → large | Realized, small → large | Realized Δ | 95% interval |",
            "| 模型 | 预测回报，小 → 大 | 实测回报，小 → 大 | 实测变化 | 95% 区间 |",
        ),
        "|---|---:|---:|---:|---:|",
    ]
    for k in LABELS:
        if k not in op:
            continue
        r = op[k]
        lines.append(
            f"| [{label(k)}](records/search-open/{k}/) | {comparison(r, 'predicted')} | {comparison(r, 'observed')} | {delta(r, 'observed')} | {ci(r, 'observed')} |"
        )
    a = op["frozen"]
    b = op["repeat-500"]
    lines.extend(
        [
            "",
            tr(
                f"For frozen JEPA, the larger search raised predicted return by {delta(a, 'predicted')} and changed realized return by {delta(a, 'observed')}. The 500-episode repeat changed realized return by {delta(b, 'observed')}. The effect depends on the model being searched.",
                f"冻结模型扩大搜索后，预测回报变化 {delta(a, 'predicted')}，实测回报变化 {delta(a, 'observed')}。在部署 500 轮的独立复跑权重上，实测回报变化为 {delta(b, 'observed')}。加大搜索的效果随预测器而变。",
            ),
            "",
            tr(
                "¹ The 500-episode Cube row uses one separately repeated run with a verified predictor digest. Each 16-episode row averages three deployment seeds. Frozen JEPA has one checkpoint. Intervals resample the 92 paired starts 10,000 times after averaging across available checkpoints. They describe start variation conditional on these weights.",
                "¹ Cube 的 500 轮模型来自一次独立复跑，已核对预测器参数摘要。16 轮的每行有三次部署，冻结模型只有一份权重。先逐起点对已有权重的结果取平均，再对 92 个起点做 10,000 次有放回配对重采样。区间只反映给定权重下起点的变化。",
            ),
            "",
            tr("## Where does the prediction error increase?", "## 预测误差主要增加在哪一步？"),
            "",
            tr(
                "Call the predicted return P, the same reward head’s return on actual simulator images H, and the true simulator return R. The identity P − R = (P − H) + (H − R) splits the mismatch at the input of the frozen reward head. Each entry below is the large-search value minus the small-search value.",
                "P 是模型预测回报，H 是把模拟器真实画面交给同一奖励头得到的回报，R 是模拟器真实回报。用 P − R = (P − H) + (H − R) 在奖励头输入处拆开误差。下表每一列都是扩大搜索后的变化量。",
            ),
            "",
            tr(
                "| Checkpoint | Δ(P − R) | Δ(P − H) | Δ(H − R) | Both plans ran 25 steps | Δ(P − R) on those pairs |",
                "| 模型 | 总偏差变化 | 换成真实画面消除的差值变化 | 真实画面评分偏差变化 | 两边都执行满 25 步的配对数 | 这些配对的总偏差变化 |",
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k in LABELS:
        if k not in op:
            continue
        r = op[k]
        other = f"{float(r['optimism_delta_both_25']):+.3f}" if r["optimism_delta_both_25"] else "—"
        lines.append(
            f"| {label(k)} | {delta(r, 'optimism')} | {delta(r, 'prediction_gap')} | {delta(r, 'head_gap')} | {r['both_25']}/{int(r['starts']) * int(r['models'])} | {other} |"
        )
    lines.extend(
        [
            "",
            tr(
                "Most of the increase for frozen JEPA disappears when the head sees actual images. This is a score decomposition. It cannot isolate a causal contribution from the dynamics network alone, since the reward head can also behave differently on predicted latents. The full-length subset is a sensitivity check conditioned on the outcomes.",
                "冻结模型新增的偏差，大部分在改用真实画面时消失。这是分数层面的分解。奖励头在预测表征上的响应也可能变化，无法把全部差值归因于动力学网络。两边都走满 25 步的子集按执行结果筛选，只作为敏感性检查。",
            ),
            "",
        ]
    )
    path = inputs / "search.csv"
    if path.exists():
        rows = read(path)
        primary = [r for r in rows if r["split"] == "additional"]
        assert len(primary) == 10 and all(int(r["n_starts"]) == 92 for r in primary)
        lines.extend(
            [
                tr("## Closed loop · replan every five steps", "## 闭环 · 每 5 步重新规划"),
                "",
                tr(
                    "Run a full episode of up to 50 steps, replan after every action block and keep model weights fixed. Here the outcome is the final task score in [0, 1]. This metric can move differently from the first plan’s discounted return.",
                    "模型权重固定，每执行一个动作块就重新规划，最多执行 50 步。这里统计取值在 [0, 1] 的终点任务得分。它与上面的首段折扣回报可能呈现不同的变化。",
                ),
                "",
                tr(
                    "| Shift | Checkpoint | Small | Large | Change | 95% interval | Hit rate, small → large |",
                    "| 扰动 | 模型 | 小搜索 | 大搜索 | 得分变化 | 95% 区间 | 命中率，小 → 大 |",
                ),
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in primary:
            name = "Cube" if r["task"] == "cube" else "Two-Room"
            lines.append(
                f"| {name} | {label(r['method'])} | {float(r['score_32_3']):.3f} | {float(r['score_256_6']):.3f} | {float(r['score_change']):+.3f} | {ci(r, 'score')} | {float(r['hit_32_3']):.1%} → {float(r['hit_256_6']):.1%} |"
            )
        lines.extend(
            [
                "",
                tr(
                    "Two-Room uses grid rotation and three archived 500-episode predictors. Cube uses quadratic coupling and the single repeat above. The [full table](tables/search.csv) also separates the first eight starts and all 100. The pilot includes 32 × 6 and 256 × 3 settings. The 92-start follow-up varies population size and iterations jointly, keeping the elite fraction at 1/8.",
                    "Two-Room 使用网格旋转和三份原始 500 轮权重。Cube 使用二次串扰和上面的一份独立复跑权重。[完整表](tables/search.csv)还分别列出最初 8 个和全部 100 个起点。最初 8 个起点另测了 32 × 6 和 256 × 3 两种配置。其余 92 个起点同时改变候选数与迭代轮数，精英比例固定为 1/8。",
                ),
                "",
            ]
        )
        lines += [
            tr(
                "### How does search change the apparent benefit of adaptation?",
                "### 搜索预算会改变适应带来的优势吗？",
            ),
            "",
            tr(
                "For each start we subtract the frozen score from the adapted score twice, once at each budget. The last columns show how much that advantage changes with the larger search. The paired interval resamples the four measurements together. A positive difference can also arise because the frozen planner gets worse.",
                "对同一起点，在小预算和大预算下分别计算适应后得分减去冻结得分。用后者减去前者，得到扩大搜索时适应优势的变化。重采样时，同一起点的四组测量一起抽取。正值也可能来自冻结模型自身的退步。",
            ),
            "",
            tr(
                "| Task | Checkpoint | Advantage, small | Advantage, large | Change | 95% interval |",
                "| 任务 | 权重 | 小搜索下的优势 | 大搜索下的优势 | 优势变化 | 95% 区间 |",
            ),
            "|---|---|---:|---:|---:|---:|",
        ]
        for task, curve in [("cube", "repeat-500"), ("two", "archive-500")]:
            group = {r["method"]: r for r in primary if r["task"] == task}
            for method in ["dense-replay", curve]:
                r = group[method]
                a, b = (
                    float(r[k]) - float(group["frozen"][k]) for k in ["score_32_3", "score_256_6"]
                )
                assert abs(b - a - float(r["score_interaction_value"])) < 1e-7
                name = "Cube" if task == "cube" else "Two-Room"
                lines.append(
                    f"| {name} | {label(method)} | {a:+.3f} | {b:+.3f} | {b - a:+.3f} | {ci(r, 'score_interaction')} |"
                )
        lines += [
            "",
            tr(
                "The two budgets here change evaluation only. The 16-episode and 500-episode models also used different planning budgets during training, so comparing the two checkpoints does not isolate the effect of time alone.",
                "表内两种预算只在评测时切换。16 轮和 500 轮模型在采集训练经验时也用了不同的规划预算，跨这两组比较无法单独识别训练时长的影响。",
            ),
            "",
        ]
    lines.extend(collection_table(inputs, zh))
    lines.append(
        tr(
            "[Commands and interpretation](../../experiments/v2/#search-budget-diagnostics) · [Recompute from records](../../scripts/rebuild_v2.py)",
            "[实验命令和口径](../../experiments/v2/#search-budget-diagnostics) · [从记录重新统计](../../scripts/rebuild_v2.py)",
        )
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--tables", type=Path, default=ROOT / "results/v2/tables")
    ap.add_argument("--out", type=Path, default=ROOT / "results/v2")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for zh in [True, False]:
        (args.out / ("search.zh-CN.md" if zh else "search.md")).write_text(
            note(args.tables, zh), encoding="utf8"
        )
