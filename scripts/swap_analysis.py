"""Recompute the Two-Room one-proposal intervention, with paired start intervals."""

import argparse
import csv
from pathlib import Path
import json

import numpy as np
from paired_intervals import interval_rng, mean_interval
from plan_panel import ORDER

ROOT = Path(__file__).resolve().parents[1]
JUDGES = ("frozen", "dense-replay")
SLOT = ORDER.index("dense-replay")
KEEP = [i for i in range(16) if i != SLOT]
GAMMA = np.power(0.99, np.arange(1, 6))


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def verify_group(base, shift, seed):
    folder = base / "rank/two" / shift / f"run{seed}"
    short = read(folder / "ranking.json")
    rescored = read(base / f"diagnostics/long-{shift}-{seed}.json")
    source = read(base / "paired/two" / shift / "frozen.json")["spec"]["hashes"]
    trial = read(base / f"proposal-swap/{shift}/run{seed}.json")
    assert (trial["task"], trial["shift"], trial["seed"]) == ("two", shift, seed)
    assert (trial["source_episodes"], trial["replacement_episodes"], trial["slot"]) == (
        16,
        500,
        SLOT,
    )
    assert trial["source_parameters"] == source
    fitted = trial["adapted_parameters"]
    assert set(fitted) == set(source)
    assert {k for k in fitted if fitted[k] != source[k]} == {
        "action_encoder",
        "predictor",
        "pred_proj",
    }
    assert short["complete"] and short["config"]["order"] == ORDER
    assert (
        short["config"]["trained_episodes"] == 16
        and short["config"] == rescored["candidate_source"]
    )
    assert short["config"]["seed"] == seed and short["config"]["shift"] == shift
    assert len(short["states"]) == len(rescored["states"]) == len(trial["states"]) == 32
    formal_file = base / "formal-rank/two" / shift / f"run{seed}/ranking.json"
    late = read(formal_file) if formal_file.exists() else None
    if late is not None:
        assert late["config"] == dict(short["config"], trained_episodes=500)
        assert 0 <= len(late["states"]) <= 32
        assert late["complete"] == (len(late["states"]) == 32)
        # This is an optional independent replay. Its points never enter
        # the 32 swap observations. Compare only complete groups, just as
        # audit_rankings.py does when reading a live experiment folder.
        if not late["complete"]:
            print("Deferred auxiliary replay check for", shift, seed, "until all states are ready")
            late = None
    result = []
    for i, (st, long, change) in enumerate(
        zip(short["states"], rescored["states"], trial["states"])
    ):
        assert st["seed"] == long["seed"] == change["seed"]
        assert change["context_sha"] == st["context_sha"]
        goal = int(change["steps"])
        assert 1 <= goal <= 25
        new = np.asarray(change["proposal"], dtype=np.float32)
        scores = np.asarray(change["scores"])
        assert new.shape == (5, 10) and abs(new).max() <= 1.00001
        assert scores.shape == (5,) and 0 <= scores.min() <= scores.max() <= 1.000001
        last = (goal - 1) // 5
        np.testing.assert_allclose(scores[last:], scores[last], rtol=0, atol=1e-8)
        if "commands" in st:
            plans = np.array(st["commands"], dtype=np.float32)
            block = np.array(st["block_scores"])
        else:
            with np.load(folder / f"seed-{st['seed']}.npz", allow_pickle=False) as blob:
                plans, block = blob["candidates"], blob["scores"]
        assert plans.shape == (16, 5, 10) and block.shape == (16, 5)
        before = block @ GAMMA
        np.testing.assert_allclose(before, st["actual"], atol=1e-8, rtol=0)
        after = before.copy()
        after[SLOT] = scores @ GAMMA
        if late is not None:
            gate = late["states"][i]
            assert gate["context_sha"] == st["context_sha"] and gate["seed"] == st["seed"]
            if "commands" in gate:
                np.testing.assert_array_equal(new, np.asarray(gate["commands"][SLOT], np.float32))
            np.testing.assert_allclose(after[SLOT], gate["actual"][SLOT], rtol=0, atol=1e-7)
        row = dict(
            shift=shift,
            run=seed,
            start=st["seed"],
            old_proposal=before[SLOT],
            new_proposal=after[SLOT],
            old_best=before.max(),
            new_best=after.max(),
            improves_best=int(after[SLOT] > before.max() + 1e-6),
            steps=goal,
        )
        replays = set()
        for judge, name in zip(JUDGES, ("frozen", "ttt")):
            p = change["predictions"][judge]
            v0, v1 = np.array(p["before"]), np.array(p["after"])
            assert v0.shape == v1.shape == (16,) and np.isfinite(v0).all() and np.isfinite(v1).all()
            raw = st["methods"]["frozen"]["predicted"] if name == "frozen" else long["predicted500"]
            np.testing.assert_allclose(v0, raw, atol=1e-5, rtol=0)
            np.testing.assert_allclose(v0[KEEP], v1[KEEP], atol=1e-5, rtol=0)
            assert v0.argmax() == np.argmax(raw)
            if late is not None:
                np.testing.assert_allclose(
                    v1[SLOT], gate["methods"][judge]["predicted"][SLOT], atol=1e-5, rtol=0
                )
            # Replacing one score only must preserve the winner even in
            # lower precision. Reject unexplained flips among unchanged plans.
            fixed = v0.copy()
            fixed[SLOT] = v1[SLOT]
            a, b = int(v0.argmax()), int(v1.argmax())
            assert b == fixed.argmax()
            replays.add(a)
            if b != SLOT:
                replays.add(b)
            row.update(
                {
                    name + "_before_index": a,
                    name + "_after_index": b,
                    name + "_selected_new": int(b == SLOT),
                    name + "_before": before[a],
                    name + "_after": after[b],
                    name + "_gain": after[b] - before[a],
                }
            )
        assert sorted(replays) == change["verified"]
        row["selector_gap_before"] = row["ttt_before"] - row["frozen_before"]
        row["selector_gap_after"] = row["ttt_after"] - row["frozen_after"]
        row["interaction"] = row["ttt_gain"] - row["frozen_gain"]
        assert (
            abs(row["interaction"] - row["selector_gap_after"] + row["selector_gap_before"]) < 1e-8
        )
        result.append(row)
    return result


def aggregate(shift, rows):
    keys = sorted({r["run"] for r in rows})
    assert len(rows) == len({r["start"] for r in rows}) == 32 * len(keys)
    out = dict(shift=shift, runs=len(keys), starts=len(rows))
    for k in (
        "old_best",
        "new_best",
        "frozen_before",
        "frozen_after",
        "ttt_before",
        "ttt_after",
        "frozen_gain",
        "ttt_gain",
        "selector_gap_before",
        "selector_gap_after",
        "interaction",
    ):
        vals = [[r[k] for r in rows if r["run"] == s] for s in keys]
        _, n, value, low, high = mean_interval(
            vals, interval_rng("two", shift, "single-swap", k), 10000
        )
        assert n == len(rows)
        out[k] = value
        if k in ("frozen_gain", "ttt_gain", "interaction", "selector_gap_after"):
            out[k + "_lo"] = low
            out[k + "_hi"] = high
    improved = [r for r in rows if r["improves_best"]]
    out["improves_best"] = len(improved)
    for judge in ["frozen", "ttt"]:
        out[judge + "_picked"] = sum(r[judge + "_selected_new"] for r in rows)
        out[judge + "_better"] = sum(r[judge + "_gain"] > 1e-6 for r in rows)
        out[judge + "_worse"] = sum(r[judge + "_gain"] < -1e-6 for r in rows)
        out[judge + "_unchanged"] = len(rows) - out[judge + "_better"] - out[judge + "_worse"]
        out[judge + "_picked_improvement"] = sum(r[judge + "_selected_new"] for r in improved)
    return out


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify_explorer(inputs, template, viewer):
    """Bind every embedded trace and selector to the released run records."""
    prefix, suffix = template.read_text(encoding="utf8").split("__EXPERIMENT_DATA__")
    page = viewer.read_text(encoding="utf8")
    assert page.startswith(prefix) and page.endswith(suffix)
    data = json.loads(page[len(prefix) : -len(suffix)])
    table = {(r["shift"], r["seed"]): r for r in data["records"]}
    assert len(data["records"]) == len(table) == 192
    eligible = []
    for shift in ("grid", "wave"):
        for seed in range(3):
            pool = read(inputs / "rank/two" / shift / f"run{seed}/ranking.json")
            edits = read(inputs / f"proposal-swap/{shift}/run{seed}.json")
            peers = read(inputs / f"cross-selectors/{shift}/run{seed}.json")
            for idx, (st, change) in enumerate(zip(pool["states"], edits["states"])):
                row = table[shift, st["seed"]]
                assert row["slot"] == SLOT and row["run"] == seed
                vals = row["traces"]
                x = np.asarray([v["path"] for v in vals])
                assert x.shape == (17, 26, 2) and 0 <= x.min() <= x.max() < 224
                assert (x[:, 0] == x[0, 0]).all()
                goal = np.array(row["target"])
                np.testing.assert_allclose(goal, [164.0, 112.0])
                if "block_scores" in st:
                    blocks = np.asarray(st["block_scores"])
                else:
                    bank = inputs / "rank/two" / shift / f"run{seed}" / f"seed-{st['seed']}.npz"
                    with np.load(bank, allow_pickle=False) as raw:
                        blocks = raw["scores"]
                commands = np.vstack([blocks, np.asarray(change["scores"])])
                np.testing.assert_allclose(
                    [v["rewards"] for v in vals], commands, atol=1e-8, rtol=0
                )
                np.testing.assert_allclose(
                    [v["total"] for v in vals], commands @ GAMMA, atol=1e-8, rtol=0
                )
                # The viewer rounds coordinates to 0.001 pixels. The simulator
                # itself uses the unrounded position to decide which room it is in.
                ends = x[:, 5::5]
                door = np.array([112.0, 49.0])
                length = np.where(
                    ends[:, :, 0] < 112,
                    np.linalg.norm(ends - door, axis=-1) + np.linalg.norm(door - goal),
                    np.linalg.norm(ends - goal, axis=-1),
                )
                test = np.abs(ends[:, :, 0] - 112) > 0.001
                np.testing.assert_allclose(
                    np.exp(-length / 64.0)[test], commands[test], atol=2e-5, rtol=0
                )
                for trace, points in zip(vals, x):
                    length = int(trace["steps"])
                    assert 1 <= length <= 25
                    if length < 25:
                        assert trace["hit"] and np.all(points[length:] == points[length])
                other = peers["states"][idx]
                assert other["seed"] == st["seed"]
                expected = dict(change["predictions"])
                for model, judgment in other["predictions"].items():
                    if model not in ("frozen", f"{shift}-run{seed}"):
                        expected[model] = judgment
                assert set(expected) == set(row["choice"]) and len(expected) == 7
                for model, judgment in expected.items():
                    comp = row["choice"][model]
                    for phase in ("before", "after"):
                        scores = judgment[phase]
                        assert comp[phase] == int(np.argmax(scores))
                        assert comp[phase + "_scores"] == scores
                        rank = np.argsort(-np.asarray(scores), kind="stable")
                        assert comp[phase + "_rank"] == int(np.flatnonzero(rank == SLOT)[0]) + 1
                increase = vals[-1]["total"] - max(v["total"] for v in vals[:-1])
                if (
                    seed
                    and shift == "grid"
                    and increase > 1e-6
                    and row["choice"]["frozen"]["after"] != SLOT
                    and row["choice"]["dense-replay"]["after"] == SLOT
                ):
                    eligible.append((increase, row["seed"]))
    assert (
        data["shift"] == "grid" and data["start"] == sorted(eligible)[(len(eligible) - 1) // 2][1]
    )
    print("Verified the explorer, 3,264 traces, 16,320 block scores and the example selection.")


def render(data, zh, cross=None):
    tr = lambda en, cn: cn if zh else en
    lines = [
        tr("# Does a better proposal change the decision?", "# 换入一个更好的方案，模型能选中吗？"),
        "",
        tr(
            "[简体中文](swap.zh-CN.md) · [Per-state scores](tables/swap-starts.csv) · [Intervals](tables/swap.csv) · [Code](../../experiments/v2/#replace-one-proposal)",
            "[English](swap.md) · [逐状态得分](tables/swap-starts.csv) · [配对区间](tables/swap.csv) · [实验代码](../../experiments/v2/#replace-one-proposal)",
        ),
        "",
        tr(
            "This supplementary experiment by [@ZhengQingJing](https://github.com/ZhengQingJing) uses the [16-plan pools](plans.md). We replace just the proposal from the 16-episode JEPA-TTT model with a new one from the 500-episode model. Both proposals use the same random seed, 256 CEM candidates, 32 elites and six iterations. The other 15 proposals, visual context, reward head and simulator state stay fixed.",
            "这是 [@ZhengQingJing](https://github.com/ZhengQingJing) 在论文复现之外做的补充对照。沿用[每个状态的 16 个候选](plans.zh-CN.md)，只把第 16 轮 JEPA-TTT 提出的方案换成第 500 轮的提案。两次提案使用相同随机种子，每轮采样 256 个候选，保留 32 个，迭代 6 轮。其余 15 个方案、图像上下文、奖励头和模拟器初态都保持一致。",
        ),
        "",
        tr(
            "Both frozen JEPA and the 500-episode JEPA-TTT model score both pools. The simulator replays each selected plan from the same start. The return sums five block-end scores discounted by 0.99 per block, with terminal scores held after a hit. Higher is better. No replanning occurs during the 25-step replay.",
            "冻结 JEPA 和第 500 轮 JEPA-TTT 都对替换前后的两组方案打分。模拟器从相同起点重放它们选中的方案。每 5 步记一次分，共取五次得分按 0.99 逐块折扣求和，越高越好。提前命中后保持终点得分。25 步内不重新规划。",
        ),
        "",
    ]
    lines.extend(
        [
            tr(
                "[Download the interactive replay](https://github.com/ZhengQingJing/jepa-ttt-reproduction/raw/refs/heads/main/docs/media/v2-swap-explorer.html) and open it in your browser. You can try every state, switch the proposal and inspect any of the 16 paths. The page runs offline.",
                "[下载交互回放](https://github.com/ZhengQingJing/jepa-ttt-reproduction/raw/refs/heads/main/docs/media/v2-swap-explorer.html)，保存后用浏览器打开。可以切换全部状态，查看替换前后的排名、模拟器轨迹和逐个候选的回报。页面可离线使用。",
            ),
            "",
            "![Two-Room · one changed proposal](../../docs/media/v2-swap.webp)",
            "",
            tr(
                "The replay illustrates a disagreement, selected from the follow-up grid states where only the adapted selector picked a proposal that beat all 16 original plans. We use the lower median increase in the best available return within this subset. All starts enter the first table.",
                "动画专门展示两种模型选择不同的情形。在后续 64 个网格状态中，筛出新提案超过全部旧方案且仅适应模型选中它的样例，按最高可得回报的增幅排序，取中间一例。若有两例居中，取增幅较小的那例。第一张表统计所有网格状态。",
            ),
            "",
        ]
    )
    for group in data:
        h = group["shift"]
        name = tr("Grid rotation", "网格旋转") if h == "grid" else tr("Spatial wave", "空间波动")
        if h == "grid" and group["starts"] == 64:
            name += tr(" · remaining 64 states", " · 单看其余 64 个状态")

        def gap(k):
            return f"{group[k]:+.3f} [{group[k + '_lo']:+.3f}, {group[k + '_hi']:+.3f}]"

        n = group["starts"]
        wins = group["improves_best"]
        lines.extend(
            [
                "## " + name,
                "",
                tr(
                    f"Across {n} states the best available realized return moved from {group['old_best']:.3f} to {group['new_best']:.3f}. At {wins} states, the new proposal beat **all 16 original plans** by more than 10⁻⁶.",
                    f"这 {n} 个状态中，候选集合的实际最高回报均值从 {group['old_best']:.3f} 变成 {group['new_best']:.3f}。有 {wins} 个状态的新提案超过了**原有全部 16 个方案**，判定阈值为 10⁻⁶。",
                ),
                "",
                tr(
                    "| Selector | Before | After | Change and 95% interval | Chose replacement | Chose when it beat all originals |",
                    "| 评分模型 | 替换前回报 | 替换后回报 | 变化及 95% 区间 | 选中新提案 | 新提案超过原有全部方案时选中 |",
                ),
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for k, label in [("frozen", tr("Frozen JEPA", "冻结 JEPA")), ("ttt", "JEPA-TTT")]:
            best = f"{group[k + '_picked_improvement']}/{wins}" if wins else "—"
            lines.append(
                f"| {label} | {group[k + '_before']:.3f} | {group[k + '_after']:.3f} | {gap(k + '_gain')} | {group[k + '_picked']}/{n} | {best} |"
            )
        lines.extend(
            [
                "",
                tr(
                    f"The change in the JEPA-TTT advantage over frozen was {gap('interaction')}. After the replacement, JEPA-TTT earned more at {group['ttt_better']} states, less at {group['ttt_worse']} and the same at {group['ttt_unchanged']} (tolerance 10⁻⁶).",
                    f"用 JEPA-TTT 的回报变化减去冻结模型的回报变化，得到 {gap('interaction')}。替换后，JEPA-TTT 的实际回报在 {group['ttt_better']} 个状态提高，在 {group['ttt_worse']} 个状态下降，在 {group['ttt_unchanged']} 个状态持平（容差 10⁻⁶）。",
                ),
                "",
            ]
        )
    lines.extend(
        [
            *(cross or []),
            tr("## Reading the comparison", "## 如何解读"),
            "",
            tr(
                "The first 32 grid states suggested this test. The 64-state table excludes them. All states come from the existing ranking study. We resample whole paired states within each fixed deployment 10,000 times, weighting deployments equally. These intervals describe start variation. The last column is a retrospective subset defined by the true outcome.",
                "最初 32 个网格状态启发了这个检验，另列的 64 个状态排除了这批样本。所有状态都来自先前的排序实验。区间按每次部署内的配对状态重采样 10,000 次，再对各次部署等权平均，只反映给定模型下的起点波动。最后一列是按实际回报事后筛出的子集。",
            ),
            "",
            tr(
                "Comparing rows at fixed proposals isolates the selector. Comparing columns within a row changes one proposal. The early and late generators had different training budgets and experience. The late selector also generates the replacement. The results are specific to these pools, with no claim about arbitrary externally supplied routes.",
                "固定一列比较两行，可以单独看评分模型的作用。固定一行比较前后两列，可以看替换一个候选的作用。早期和后期提案模型在训练时使用的预算、采集的经验都有差别，后期提案也来自参与评分的 JEPA-TTT。这个实验只能回答这些候选池里的选择问题。",
            ),
            "",
            tr(
                "[Raw changes and scores](records/proposal-swap/) · [500-episode model controls](controls.md)",
                "[替换的指令和打分记录](records/proposal-swap/) · [500 轮模型对照](controls.zh-CN.md)",
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main(args):
    summaries = []
    states = []
    for shift in ["grid", "wave"]:
        obs = [r for seed in range(3) for r in verify_group(args.inputs, shift, seed)]
        summaries.append(aggregate(shift, obs))
        if shift == "grid":
            summaries.append(aggregate(shift, [r for r in obs if r["run"] != 0]))
        states.extend(obs)
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "tables/swap-starts.csv", states)
    write_csv(args.out / "tables/swap.csv", summaries)
    cross = {}
    if all(
        (args.inputs / f"cross-selectors/{h}/run{seed}.json").is_file()
        for h in ["grid", "wave"]
        for seed in range(3)
    ):
        from audit_cross_selectors import explain, export

        panels = export(args.inputs, args.out / "tables")
        cross = {zh: explain(panels, zh) for zh in (True, False)}
    for zh in [True, False]:
        (args.out / ("swap.zh-CN.md" if zh else "swap.md")).write_text(
            render(summaries, zh, cross.get(zh)), encoding="utf-8"
        )
    print("Verified", len(states), "matched one-proposal replacements.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    p.add_argument("--out", type=Path, default=ROOT / "results/v2")
    main(p.parse_args())
