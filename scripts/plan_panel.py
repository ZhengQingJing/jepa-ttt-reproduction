"""Verify and summarize fixed-candidate counterfactuals under eight shifts.

The simulator scores in the records are held out from adaptation. We can
recompute decisions and intervals without a GPU. Use --export-pools to
recreate the numerical .npz inputs to the simulator replay scripts.
"""

from argparse import ArgumentParser
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np

from audit_rankings import audit
from benchmark_index import SHIFTS
from paired_intervals import interval_rng, mean_interval

ROOT = Path(__file__).resolve().parents[1]
ORDER = [
    "frozen",
    "dense-replay",
    "action-only",
    "full",
    "sparse-replay",
    "correction",
    "ada-retained",
]
NAMES = ["Frozen", "JEPA-TTT", "Action", "Full", "Sparse", "Correction", "Ada"]
LONG = "archive-500"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_block(folder, st, task, export):
    """Scores are sampled after each five-step block. Completed goals are held."""
    seed = st["seed"]
    dim = 15 if task == "cube" else 10
    prefix = np.asarray(st["prefix"], dtype=np.float32)
    if "commands" in st:
        commands = np.asarray(st["commands"], dtype=np.float32)
        scores = np.asarray(st["block_scores"], dtype=np.float64)
    else:
        with np.load(folder / f"seed-{seed}.npz", allow_pickle=False) as ar:
            np.testing.assert_array_equal(prefix, ar["prefix"])
            commands, scores = ar["candidates"], ar["scores"]
    assert prefix.shape == (2, 5, dim // 5) and commands.shape == (16, 5, dim)
    assert scores.shape == (16, 5) and 0 <= scores.min() <= scores.max() <= 1.00001
    assert np.abs(commands).max() <= 1.00001 and np.abs(prefix).max() <= 1.00001
    np.testing.assert_array_equal(
        commands[7:],
        np.random.default_rng(seed + 509).uniform(-1, 1, (9, 5, dim)).astype(np.float32),
    )
    np.testing.assert_allclose(
        scores @ np.power(0.99, np.arange(1, 6)), st["actual"], atol=1e-8, rtol=0
    )
    if export:
        np.savez_compressed(
            export / f"seed-{seed}.npz", prefix=prefix, candidates=commands, scores=scores
        )


def metrics(pred, actual, record):
    assert len(pred) == len(actual) == 16 and all(np.isfinite(pred))
    pairs = [(i, j) for i, j in combinations(range(16), 2) if abs(actual[i] - actual[j]) > 1e-6]
    right = sum((pred[i] - pred[j]) * (actual[i] - actual[j]) > 0 for i, j in pairs)
    chosen = max(range(16), key=pred.__getitem__)
    assert (record["valid_pairs"], record["correct_pairs"], record["chosen"]) == (
        len(pairs),
        right,
        chosen,
    )
    assert record["accuracy"] == (right / len(pairs) if pairs else None)
    np.testing.assert_allclose(
        [record["selected_return"], record["regret"]],
        [actual[chosen], max(actual) - actual[chosen]],
        atol=1e-7,
        rtol=0,
    )
    return dict(
        selected=actual[chosen],
        accuracy=record["accuracy"],
        regret=record["regret"],
        selected7=actual[max(range(7), key=pred.__getitem__)],
        random_selected=float(chosen >= 7),
    )


def one_group(root, task, shift, seed, export):
    key = Path(task, shift, f"run{seed}")
    bank = root / "rank" / key
    file = bank / "ranking.json"
    assert len(audit(file)) == 7
    x = load(file)
    cfg = x["config"]
    assert (cfg["task"], cfg["shift"], cfg["seed"], cfg["trained_episodes"]) == (
        task,
        shift,
        seed,
        16,
    )
    assert (cfg["states"], cfg["samples"], cfg["elites"], cfg["iterations"], cfg["discount"]) == (
        32,
        256,
        32,
        6,
        0.99,
    )
    assert cfg["order"] == ORDER and cfg["random_plans"] == 9
    extra = None
    if task != "pusht":
        long = load(root / "diagnostics" / f"long-{shift}-{seed}.json")
        assert long["candidate_source"] == cfg and long["seed"] == seed and long["shift"] == shift
        if task != "two":
            assert long["task"] == task and len(long["weights_sha"]) == 64
            assert long["independent_repeat"] == (task == "cube")
        extra = long["states"]
    elif shift == "action":
        replay = load(root / "diagnostics" / f"pool-{seed}.json")
        assert replay["config"] == cfg
        extra = replay["states"]
    if extra is not None:
        assert [s["seed"] for s in extra] == [s["seed"] for s in x["states"]]
    target = export / key if export else None
    if target:
        target.mkdir(parents=True, exist_ok=True)
        (target / "ranking.json").write_bytes(file.read_bytes())
    out = []
    counts = []
    for idx, st in enumerate(x["states"]):
        check_block(bank, st, task, target)
        actual = st["actual"]
        row = {}
        for k, m in enumerate(ORDER):
            r = st["methods"][m]
            row[m] = metrics(r["predicted"], actual, r)
            row[m]["own"] = actual[k]
        if task != "pusht":
            r = extra[idx]
            assert 0 <= r["frozen_check_error"] < 1e-5
            row[LONG] = metrics(r["predicted500"], actual, r["archived500"])
            for ref, key in [("frozen", "frozen"), ("dense-replay", "short")]:
                np.testing.assert_allclose(
                    r[key]["selected_return"], row[ref]["selected"], atol=1e-7, rtol=0
                )
        elif shift == "action":
            a, b = extra[idx]["raw"], extra[idx]["bounded"]
            assert a["context_sha"] == st["context_sha"]
            np.testing.assert_allclose(a["actual"], actual, atol=1e-8, rtol=0)
            if b is not None:
                for z in (a, b):
                    assert len(z["actual"]) == 16
                    assert z["valid_pairs"] == sum(
                        abs(i - j) > 1e-6 for i, j in combinations(z["actual"], 2)
                    )
                counts.append((int(a["valid_pairs"] > 0), int(b["valid_pairs"] > 0)))
        out.append(row)
    return out, counts, {st["seed"] for st in x["states"]}


def results(task, shift, groups):
    result = []
    for method in groups[0][0]:
        for metric in groups[0][0][method]:
            runs = []
            diff = []
            for group in groups:
                a = [s[method][metric] for s in group if s[method][metric] is not None]
                b = [s["frozen"][metric] for s in group if s["frozen"][metric] is not None]
                assert len(a) == len(b)
                runs.append(a)
                diff.append([x - y for x, y in zip(a, b)])
            rng = interval_rng(task, shift, method, metric)
            n, count, change, lo, hi = mean_interval(diff, rng, 10000)
            result.append(
                dict(
                    task=task,
                    shift=shift,
                    method=method,
                    metric=metric,
                    groups=n,
                    starts=count,
                    value=mean(mean(x) for x in runs if x) if count else None,
                    delta=change,
                    lo=lo,
                    hi=hi,
                )
            )
    return result


def write_note(data, counts, zh):
    tr = lambda en, cn: cn if zh else en
    cells = {(r["task"], r["shift"], r["method"], r["metric"]): r for r in data}

    def col(t, h, k, m="selected"):
        return cells[t, h, k, m]

    lines = [
        tr("# Which plan would the model pick?", "# 同一批动作，谁能选出更好的？"),
        "",
        tr(
            "[简体中文](plans.zh-CN.md) · [Training runs](short.md) · [All metrics](tables/plans.csv) · [Plans and outcomes](records/rank/)",
            "[English](plans.md) · [训练记录](short.zh-CN.md) · [全部指标](tables/plans.csv) · [动作和实测回报](records/rank/)",
        ),
        "",
        tr(
            "At each of 768 states, seven controllers propose one plan each. Nine random plans make a common set of 16. Every controller scores all 16 without access to the simulator returns. The simulator evaluates the plans from the same state to check how well each first choice works.",
            "在 768 个状态上，7 个控制器各提一个方案，再加 9 个随机方案。每个控制器都给同一组 16 个方案打分。模拟器从同一状态逐条执行，检查模型选中的方案实际能拿多少分。",
        ),
        "",
        tr(
            "Each state follows two five-step moves by the frozen controller. We check that all three context frames match after each reset. Each proposal spans 25 steps. The simulator returns one score every five steps and holds the score after a goal hit. We sum those five values with weights 0.99¹ through 0.99⁵. This is an open-loop return. The [main table](benchmarks.md) measures performance with replanning.",
            "冻结控制器先走两个动作块，每块 5 步。每次复位后都校验三帧上下文完全一致。候选计划一次走完 25 步，模拟器每 5 步打一次分，提前命中后保持得分。下面的回报是五次得分分别乘 0.99¹ 到 0.99⁵ 后的和。[主实验](benchmarks.zh-CN.md)会在执行过程中反复规划，两个指标要分开看。",
        ),
        "",
        tr("## Realized return of the selected plan", "## 选中方案的真实回报"),
        "",
        tr(
            "The six adapted controllers have 16 deployment episodes each. The planner here uses 256 candidates and six iterations for every proposal. The 500-episode predictor only rescores the same set. It cannot add a plan of its own.",
            "六个适应后的控制器都只部署过 16 轮。生成候选时统一使用 256 个样本、6 轮 CEM。最后一列让训练 500 轮的预测器重新给同一批方案打分，它无法加入自己的方案。",
        ),
        "",
        "| "
        + tr("Shift", "扰动")
        + " | "
        + " | ".join(NAMES)
        + " | "
        + tr("Rescore 500", "500 轮重评")
        + " |",
        "|---|" + "---:|" * 8,
    ]
    for task, shift, en, cn in SHIFTS:
        cells1 = [f"[{tr(en, cn)}](records/rank/{task}/{shift}/)"] + [
            f"{col(task, shift, k)['value']:.3f}" for k in ORDER
        ]
        cells1.append("—" if task == "pusht" else f"{col(task, shift, LONG)['value']:.3f}")
        lines.append("| " + " | ".join(cells1) + " |")
    lines.extend(
        [
            "",
            tr(
                "Action trains the action encoder alone. Full updates the visual and prediction networks with SIGReg. Sparse uses sparse replay. Correction learns an action residual. Ada retains AdaJEPA updates across episodes.",
                "Action 只更新动作编码器。Full 联合训练视觉和预测网络，加入 SIGReg。Sparse 使用稀疏回放。Correction 学习动作残差。Ada 跨轮保留 AdaJEPA 更新。",
            ),
            "",
            tr(
                "## How much changes with the candidate set held fixed?",
                "## 固定候选后，选出的回报变化有多大？",
            ),
            "",
            tr(
                "Differences below use the frozen selector as the reference. The last column removes the nine random plans and repeats selection on the seven controller proposals.",
                "以下均为相对冻结模型的变化。最后一列拿掉 9 个随机方案，只在 7 个控制器提出的方案中重新选择。",
            ),
            "",
            tr(
                "| Shift | Distinguishable states | JEPA-TTT 16 | Rescore 500 · 95% interval | Rescore 500 · seven only |",
                "| 扰动 | 有可区分方案的状态 | JEPA-TTT 16 轮 | 500 轮重评及 95% 区间 | 500 轮重评，仅 7 个方案 |",
            ),
            "|---|---:|---:|---:|---:|",
        ]
    )
    for t, h, en, cn in SHIFTS:
        s = col(t, h, "dense-replay")["delta"]
        p = col(t, h, "frozen", "accuracy")["starts"]
        change = alt = "—"
        if t != "pusht":
            x = col(t, h, LONG)
            change = f"{x['delta']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
            alt = f"{col(t, h, LONG, 'selected7')['delta']:+.3f}"
        lines.append(f"| {tr(en, cn)} | {p}/96 | {s:+.3f} | {change} | {alt} |")
    n = len(counts)
    raw, bounded = map(sum, zip(*counts))
    lines.extend(
        [
            "",
            tr(
                "Each shift has three disjoint pools of 32 states. The 95% intervals resample states within each pool 10,000 times, giving the pools equal weight. They condition on the trained models. Two-Room uses one 500-episode checkpoint per run. Reacher uses one saved checkpoint per shift and Cube uses one independent repeat per shift, reused across all three pools. Each arm result therefore describes one trained predictor.",
                "每个扰动包含三组不重叠的状态，每组 32 个。95% 区间在各组内按状态做 10,000 次有放回抽样，再对三组等权平均。区间只反映给定模型下的起点波动。Two-Room 的三组各用对应的 500 轮权重。Reacher 每种扰动只用一份归档权重，Cube 每种扰动只用一次独立复跑的权重。这两项的三组状态均由同一份权重重评。",
            ),
            "",
            tr(
                f"PushT action rotation produced distinguishable plans on {raw}/{n} comparable states. Replaying the same commands with target clipping yielded {bounded}/{n}. A difference larger than 10⁻⁶ counts. The intervention can change the state after the prefix. See [the simulator test](../pusht-diagnostics/).",
                f"PushT 动作旋转有 {n} 个可配对起点，原始设置下 {raw} 个起点能区分候选。将旋转后的目标限幅，再执行同一批指令，能区分候选的起点变为 {bounded} 个。判定阈值是回报差超过 10⁻⁶。限幅可能改变前两段动作后的状态，详见[模拟器诊断](../pusht-diagnostics/)。",
            ),
            "",
            tr(
                "Accuracy ignores pairs whose simulator returns tie and excludes states with no comparable pairs. Selected returns and regret include every state. In [the CSV](tables/plans.csv), own is the return of the controller’s own proposal, selected is the return of its highest-ranked proposal, and regret is the gap to the best realized plan in the set. Columns delta, lo and hi compare each metric with frozen on the same states.",
                "排序正确率排除实际回报持平的方案对和没有可比方案的状态。选中回报及遗憾值保留所有状态。[CSV](tables/plans.csv) 中 own 是自身提案的回报，selected 是评分最高的方案的回报，regret 是该方案与候选中实际最优方案的差距。delta、lo 和 hi 分别对应相对冻结模型的变化及区间上下界。",
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main(args):
    rows = []
    counts = []
    for task, shift, *_ in SHIFTS:
        groups = []
        seen = set()
        for seed in range(3):
            group, extra, ids = one_group(args.inputs, task, shift, seed, args.export_pools)
            assert not ids.intersection(seen)
            seen.update(ids)
            groups.append(group)
            counts.extend(extra)
        assert len(seen) == 96
        rows.extend(results(task, shift, groups))
    base = args.out
    (base / "tables").mkdir(exist_ok=True, parents=True)
    # The plans and controller tables are independent views of the same
    # outcomes. A release rebuild must agree on both estimates and intervals.
    paired = base / "tables/paired-deltas.csv"
    if paired.is_file():
        with paired.open(encoding="utf8", newline="") as file:
            anchors = {
                (v["task"], v["shift"], v["contrast"], v["metric"]): v for v in csv.DictReader(file)
            }
        for r in rows:
            mode = "500-vs-frozen" if r["method"] == LONG else r["method"]
            metric = {"selected": "selected_return", "own": "own_plan_return"}.get(
                r["metric"], r["metric"]
            )
            anchor = anchors.get((r["task"], r["shift"], mode, metric))
            if anchor is not None:
                np.testing.assert_allclose(
                    [r["delta"], r["lo"], r["hi"]],
                    [float(anchor[k]) for k in ("mean_delta", "conditional_lo", "conditional_hi")],
                    atol=1e-7,
                    rtol=0,
                )
    with (base / "tables/plans.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for zh in [True, False]:
        (base / ("plans.zh-CN.md" if zh else "plans.md")).write_text(
            write_note(rows, counts, zh), encoding="utf8"
        )
    print("Verified 768 states, 12,288 replays and 18 rescoring groups.")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    p.add_argument("--out", type=Path, default=ROOT / "results/v2")
    p.add_argument("--export-pools", type=Path)
    main(p.parse_args())
