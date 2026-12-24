"""Build bilingual reports for completed 500-episode and episodic controls."""

from argparse import ArgumentParser
import json
from pathlib import Path

from benchmark_index import SHIFTS, read
from reacher_distribution import section as reacher_section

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


def old_pool(inputs, seed, shift="grid"):
    """Check a long selector against every return on the exact older plan bank."""
    from plan_panel import metrics
    import numpy as np

    folder = inputs / f"rank/two/{shift}" / f"run{seed}"
    b = json.loads((folder / "ranking.json").read_text())
    d = json.loads((inputs / f"diagnostics/rescore-{shift}-{seed}.json").read_text())
    assert b["complete"] and d["training_episodes"] == 500
    assert d["proposal_source"] == b["config"] and b["config"]["trained_episodes"] == 16
    assert (d["task"], d["shift"], d["seed"]) == ("two", shift, seed)
    assert len(b["states"]) == len(d["rows"]) == 32
    rows = []
    for state, item in zip(b["states"], d["rows"]):
        assert item["seed"] == state["seed"] and set(item["scores"]) == set(d["summary"])
        np.testing.assert_allclose(
            item["scores"]["frozen"]["predicted"],
            state["methods"]["frozen"]["predicted"],
            rtol=0,
            atol=1e-5,
        )
        rows.append(
            {k: metrics(r["predicted"], state["actual"], r) for k, r in item["scores"].items()}
        )
    for k, v in d["summary"].items():
        for name, target in [
            ("selected_return", "selected"),
            ("accuracy", "accuracy"),
            ("regret", "regret"),
        ]:
            sample = [row[k][target] for row in rows if row[k][target] is not None]
            np.testing.assert_allclose(v[name], np.mean(sample), rtol=0, atol=1e-7)
    return rows


def new_pool(inputs, seed, shift="grid"):
    """Regeneration changes the proposals but must preserve states and the random subset."""
    from plan_panel import ORDER, check_block
    from audit_rankings import audit
    import numpy as np

    folder = inputs / f"formal-rank/two/{shift}" / f"run{seed}"
    older = inputs / f"rank/two/{shift}" / f"run{seed}"
    r = json.loads((folder / "ranking.json").read_text())
    a = json.loads((older / "ranking.json").read_text())
    assert r["complete"] and a["complete"] and r["config"]["order"] == ORDER
    assert r["config"] == dict(a["config"], trained_episodes=500)
    summaries = audit(folder / "ranking.json")
    assert len(summaries) == 7
    for old, new in zip(a["states"], r["states"]):
        assert old["seed"] == new["seed"] and old["context_sha"] == new["context_sha"]
        assert old["prefix"] == new["prefix"]
        check_block(folder, new, "two", None)
        if "commands" in old and "commands" in new:
            assert old["commands"][7:] == new["commands"][7:]
        np.testing.assert_allclose(new["actual"][7:], old["actual"][7:], rtol=0, atol=1e-7)
    return {item["model"]: item for item in summaries}


def long_table(args, zh, shift):
    if not all((args.inputs / f"diagnostics/rescore-{shift}-{n}.json").is_file() for n in range(3)):
        return []
    from statistics import mean
    from plan_panel import ORDER

    tr = lambda en, cn: cn if zh else en
    groups = [old_pool(args.inputs, n, shift) for n in range(3)]
    common = set.intersection(*(set(group[0]) for group in groups))
    assert {"dense-replay", "frozen"} <= common
    labels = {"frozen": tr("Frozen JEPA", "冻结 JEPA"), **{k: tr(en, cn) for k, en, cn in CONTROLS}}
    intervals = {
        r["contrast"]: r
        for r in read(args.tables / "paired-deltas.csv")
        if r["task"] == "two" and r["shift"] == shift and r["metric"] == "selected_return"
    }
    rows = [
        tr(
            "## "
            + ("Grid rotation" if shift == "grid" else "Spatial wave")
            + " · judge the same plans after 500 episodes",
            "## "
            + ("网格旋转" if shift == "grid" else "空间波动")
            + " · 学习 500 轮后，谁更会挑选方案？",
        ),
        "",
        tr(
            "Each model scores the same 16 candidates at each of 96 states. We reuse the [short-run proposals](plans.md) and compare the frozen selector against 500-episode checkpoints. The final column subtracts the selected return of each row from that of JEPA-TTT. Its interval resamples states within each of three fixed runs. Only the models with three complete rescoring runs appear.",
            "对 96 个相同状态，每种模型都给同一组 16 个方案打分。候选来自[早期模型](plans.zh-CN.md)，评分用冻结模型以及适应 500 轮的模型。最后一列为 JEPA-TTT 选中方案的实测回报减去该行模型的值，区间在三组固定权重内按状态重采样。只展示已完成三组重评的模型。",
        ),
        "",
        tr(
            "| Selector | Correct pairs | Selected return | Regret | JEPA-TTT advantage · 95% interval |",
            "| 评分模型 | 方案对排序正确率 | 选中回报 | 遗憾值 | JEPA-TTT 回报差及 95% 区间 |",
        ),
        "|---|---:|---:|---:|---:|",
    ]

    def avg(k, metric):
        return mean(
            mean(row[k][metric] for row in group if row[k][metric] is not None) for group in groups
        )

    for mode in ORDER:
        if mode not in common:
            continue
        gap = "—"
        if mode != "dense-replay":
            iv = intervals["matched500-vs-" + mode]
            d = avg("dense-replay", "selected") - avg(mode, "selected")
            assert abs(d - float(iv["mean_delta"])) < 1e-7 and int(iv["eligible_states"]) == 96
            gap = (
                f"{d:+.3f} [{float(iv['conditional_lo']):+.3f}, {float(iv['conditional_hi']):+.3f}]"
            )
        rows.append(
            f"| {labels[mode]} | {avg(mode, 'accuracy'):.1%} | {avg(mode, 'selected'):.3f} | {avg(mode, 'regret'):.3f} | {gap} |"
        )
    rows += [
        "",
        tr(
            "[Rescoring records](records/diagnostics/) · [Paired estimates](tables/paired-deltas.csv)",
            "[逐状态记录](records/diagnostics/) · [配对估计](tables/paired-deltas.csv)",
        ),
        "",
    ]
    if all(
        (args.inputs / f"formal-rank/two/{shift}/run{n}/ranking.json").is_file() for n in range(3)
    ):
        pools = [new_pool(args.inputs, n, shift) for n in range(3)]
        rows += [
            tr(
                "### Regenerate the plans with 500-episode checkpoints",
                "### 改用 500 轮权重重新生成候选",
            ),
            "",
            tr(
                "We also rerun the full candidate protocol on this shift. Six adapted models and frozen JEPA generate one proposal each. The nine random sequences and the RGB context are identical to the earlier experiment. Own measures each planner’s proposal, and selected measures the choice from all 16. Changing the proposal pool also changes the best attainable return. Compare models within a table.",
                "六个已适应的模型和冻结 JEPA 各生成一个候选，另九个随机方案和三帧图像上下文与上表相同。自身提案是该模型提出的方案，选中回报是它从全部 16 个候选中选出的方案的实际表现。候选集合变化会改变可取得的最高回报，适合做表内比较。",
            ),
            "",
            tr(
                "| Model | Correct pairs | Own | Selected | Regret | Reward MSE on observations |",
                "| 模型 | 排序正确率 | 自身提案回报 | 选中回报 | 遗憾值 | 真实画面评分 MSE |",
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
        for m in ORDER:
            vals = [
                mean(p[m][field] for p in pools)
                for field in ["accuracy", "own", "chosen", "regret", "head_mse"]
            ]
            rows.append(
                f"| [{labels[m]}](records/formal-rank/two/{shift}/) | {vals[0]:.1%} | {vals[1]:.3f} | {vals[2]:.3f} | {vals[3]:.3f} | {vals[4]:.6f} |"
            )
        rows += [
            "",
            tr(
                "[Per-seed table](tables/formal-ranking.csv). Each table covers this shift only.",
                "[分种子统计](tables/formal-ranking.csv)。本表只列出这一种扰动的结果。",
            ),
            "",
        ]
    return rows


def boundary_test(args, zh):
    """Compare the one predeclared long intervention only with the matching raw seed."""
    path = args.tables / "bounded500-runs.json"
    if not path.exists():
        return []
    tr = lambda en, cn: cn if zh else en
    values = json.loads(path.read_text())
    assert len(values) == 2 and all(
        x["seed"] == 0 and x["task"] == "pusht" and x["shift"] == "action" and x["updates"] == 2203
        for x in values
    )
    data = {r["method"]: r for r in values}
    a, b = data["raw"], data["bounded"]
    assert a["times"] == b["times"] == list(range(0, 501, 50))
    paired = {
        r["metric"]: r
        for r in read(args.tables / "paired-deltas.csv")
        if r["contrast"] == "bounded-vs-raw-500"
    }
    change = paired["net_change"]
    initial = b["scores"][0] - a["scores"][0]
    final = b["scores"][-1] - a["scores"][-1]
    assert abs(final - float(paired["endpoint"]["mean_delta"])) < 1e-7
    assert abs(final - initial - float(change["mean_delta"])) < 1e-7
    assert int(change["eligible_states"]) == 100 and int(change["state_groups"]) == 1
    bounds = f"[{float(change['conditional_lo']):+.3f}, {float(change['conditional_hi']):+.3f}]"
    result = [
        tr("## PushT · single-run action boundary diagnostic", "## PushT 动作边界诊断 · 单次部署"),
        "",
        tr(
            "Both trials run 500 episodes and 2,203 updates with the same source weights, seed 0, 100 evaluation starts and full CEM. Only one branch clips the rotated target to the arena. This changes the actual simulator dynamics. The original benchmark retains raw rotation. The separate three-run sensitivity study uses 100 episodes and smaller search.",
            "两组都使用种子 0、相同的离线权重、100 个固定评测起点和完整 CEM。各部署 500 轮，更新 2,203 次。限幅组将旋转后的目标限制在场地内，会改变真实的模拟器动力学。主结果保留原始旋转。另有三次独立运行的 100 轮短对照，使用较小的搜索预算。",
        ),
        "",
        tr(
            "| Episode | Raw coverage | Bounded coverage | Raw hits | Bounded hits |",
            "| 部署轮次 | 原始覆盖率 | 限幅覆盖率 | 原始达标率 | 限幅达标率 |",
        ),
        "|---:|---:|---:|---:|---:|",
    ]
    for i, n in enumerate(a["times"]):
        result.append(
            f"| {n} | {a['scores'][i]:.3f} | {b['scores'][i]:.3f} | {a['hits'][i]:.1%} | {b['hits'][i]:.1%} |"
        )
    result += [
        "",
        tr(
            f"The difference in coverage change from episode zero, bounded minus raw, was {final - initial:+.3f}. The paired 95% interval over starts was {bounds}. This estimate comes from one training seed and cannot identify the authors’ simulator settings.",
            f"从第 0 轮到第 500 轮，限幅组覆盖率的提升量减去原始组的提升量，得到 {final - initial:+.3f}。按起点配对的 95% 区间为 {bounds}。这是一对训练结果，无法由此判断论文作者实际采用的模拟器设置。",
        ),
        "",
        tr(
            "[Raw rotation](../additional/pusht/action/run0/ttt.json) · [Bounded targets](records/bounded500/pusht/action/dense-replay/run0/result.json) · [Motion audit](../pusht-diagnostics/)",
            "[原始旋转](../additional/pusht/action/run0/ttt.json) · [目标限幅](records/bounded500/pusht/action/dense-replay/run0/result.json) · [运动诊断](../pusht-diagnostics/)",
        ),
        "",
    ]
    return result


# Reference means from JEPA-TTT v2, Table 5, trainable projection then fixed.
ADA_PAPER = {
    "grid": (0.2031, 0.2470),
    "wave": (0.5791, 0.5850),
    "joint-phase": (0.4259, 0.4266),
    "harmonic": (0.4176, 0.4183),
    "quadratic": (0.2711, 0.2965),
    "delayed": (0.1730, 0.1608),
    "action": (0.1210, 0.1042),
    "contact": (0.1864, 0.1527),
}


# Table 11 uses its own JEPA-TTT series. Table 12 matches that series
# for the sparse-replay comparison. Keep them separate from Table 4.
COMPONENT_AUC = {
    "grid": {
        "dense-replay": 0.731,
        "correction": 0.247,
        "action-only": 0.305,
        "full": 0.166,
        "sparse-replay": 0.753,
    },
    "wave": {
        "dense-replay": 0.733,
        "correction": 0.540,
        "action-only": 0.440,
        "full": 0.162,
        "sparse-replay": 0.688,
    },
    "joint-phase": {"dense-replay": 0.615, "full": 0.708},
    "harmonic": {"dense-replay": 0.520, "full": 0.606},
    "quadratic": {"dense-replay": 0.539, "correction": 0.270, "action-only": 0.406, "full": 0.478},
}


def component_gaps(args, cells, zh):
    tr = lambda en, cn: cn if zh else en
    contrasts = {
        (r["task"], r["shift"], r["contrast"]): r
        for r in read(args.tables / "paired-deltas.csv")
        if r["metric"] == "auc" and r["contrast"].startswith("ttt-vs-")
    }
    if not contrasts:
        return []
    items = []
    for t, h, en, cn in SHIFTS:
        if h not in COMPONENT_AUC:
            continue
        paper = COMPONENT_AUC[h]
        main = cells[t, h, "dense-replay"]
        for k, a, b in CONTROLS[1:5]:
            if (t, h, k) not in cells:
                continue
            comp = cells[t, h, k]
            assert comp["episodes"] == main["episodes"] == "500"
            assert int(float(comp["updates_mean"])) == int(float(main["updates_mean"])) == 250
            assert abs(float(comp["initial"]) - float(main["initial"])) < 1e-6
            iv = contrasts[t, h, "ttt-vs-" + k]
            v = float(main["auc"]) - float(comp["auc"])
            assert int(iv["state_groups"]) == 3 and int(iv["eligible_states"]) == 100
            assert abs(v - float(iv["mean_delta"])) < 1e-6
            interval = f"[{float(iv['conditional_lo']):+.3f}, {float(iv['conditional_hi']):+.3f}]"
            items.append(
                f"| {tr(en, cn)} | {tr(a, b)} | {v:+.3f} | {interval} | {paper['dense-replay'] - paper[k]:+.3f} |"
            )
    if not items:
        return []
    return [
        tr(
            "## Same update budget · how much does the learning rule matter?",
            "## 同样更新 250 次，学习方式有多大影响？",
        ),
        "",
        tr(
            "The sign is JEPA-TTT AUC minus the control AUC. A negative value favors the control. Each pair shares the initial evaluation, 500 deployment episodes, 250 updates and 64 windows per update. Their actions and resulting data can diverge. The intervals resample the 100 starts after averaging over the three deployments at each start.",
            "表内用 JEPA-TTT 的 AUC 减去对照方法的 AUC。负值表示对照方法更高。每一组都从相同的初始评测出发，部署 500 轮，更新 250 次，每批 64 个窗口。各自选择的动作和采到的数据可以不同。区间按起点先对三次部署取平均，再对 100 个起点重采样。",
        ),
        "",
        tr(
            "| Shift | Control | Measured gap | Paired 95% interval | Paper gap |",
            "| 扰动 | 对照方法 | 实测 AUC 差 | 配对 95% 区间 | 论文 AUC 差 |",
        ),
        "|---|---|---:|---:|---:|",
        *items,
        "",
        tr(
            "Only complete three-run comparisons appear. Reference differences use the respective JEPA-TTT column from [Table 11](https://arxiv.org/html/2610.00722v2#S14.SS1) for trainable components and [Table 12](https://arxiv.org/html/2610.00722v2#S14.SS2) for sparse replay. The other parts of this page also cover protocols with different update budgets.",
            "只列出三次运行都完成的对照。可训练模块的论文差值取自[表 11](https://arxiv.org/html/2610.00722v2#S14.SS1)，稀疏回放取自[表 12](https://arxiv.org/html/2610.00722v2#S14.SS2)，分别与所在表格的 JEPA-TTT 列相减。本页其他实验还包含更新预算不同的方法。",
        ),
        "",
    ]


def replay_storage(args, cells, zh):
    """Count populated windows. Exclude slack, model state and allocator overhead."""
    tr = lambda en, cn: cn if zh else en
    records = []
    for h in ("grid", "wave"):
        if ("two", h, "sparse-replay") not in cells:
            continue
        label = tr("Grid rotation", "网格旋转") if h == "grid" else tr("Spatial wave", "空间波动")
        for m, n, method in [
            ("dense-replay", 32, tr("Dense replay", "密集回放")),
            ("sparse-replay", 8, tr("Sparse replay", "稀疏回放")),
        ]:
            cell = cells["two", h, m]
            for k in range(3):
                path = (
                    ROOT / f"results/two-room-{h}/run{k}/ttt.json"
                    if m == "dense-replay"
                    else args.inputs / f"formal/two/{h}/{m}/run{k}/result.json"
                )
                d = json.loads(path.read_text())
                checks = d["checkpoints"]
                assert [p["episode"] for p in checks] == list(range(0, 501, 50))
                for p in checks[1:]:
                    windows = p["nwindows" if m == "dense-replay" else "windows_seen"]
                    assert windows == n * p["episode"]
                    assert p["updates"] == p["episode"] // 2
            entries = n * 500
            size = entries * (4 * 192 + 3 * 10) * 4 / 2**20
            records.append(
                f"| {label} | {method} | {entries:,} | {size:.1f} | {float(cell['auc']):.3f} | {float(cell['final']):.3f} | {float(cell['hit_final']):.1%} |"
            )
    if not records:
        return []
    return [
        tr(
            "## Two-Room · what does a smaller replay buffer cost?",
            "## Two-Room · 少存四分之三的窗口，效果怎样？",
        ),
        "",
        tr(
            "Both methods run for 500 episodes. Each performs 250 optimizer steps on batches of 64. Dense replay adds 32 overlapping training windows per episode. Sparse replay admits eight aligned with action blocks. Both retain the full history of admitted windows and sample it repeatedly.",
            "两组都部署 500 轮，各更新 250 次，每批 64 个窗口。密集回放每轮存入 32 个重叠窗口，稀疏回放每轮只存入 8 个与动作块对齐的窗口。两者都保留所有已存入的窗口，并从中反复抽样。",
        ),
        "",
        tr(
            "| Shift | Method | Stored windows | Data (MiB) | AUC | Final score | Final hits |",
            "| 扰动 | 采样方式 | 已存窗口 | 数据量 (MiB) | AUC | 最终得分 | 最终命中率 |",
        ),
        "|---|---|---:|---:|---:|---:|---:|",
        *records,
        "",
        tr(
            "The memory estimate counts only the tensors in populated windows. Each window contains four 192-dimensional latents and three 10-dimensional command blocks, totaling 798 float32 values or 3,192 bytes. It excludes spare capacity, the model, the optimizer and GPU workspace. Sampling less densely reduces growth by 75%. Neither method tests eviction. The number of entries still grows linearly with deployment length.",
            "数据量按实际填入的窗口估算。每个窗口包含四个 192 维表征和三个 10 维动作块，共 798 个 float32 数值，占 3,192 字节。估算不含预留空间、模型、优化器和计算时的临时显存。稀疏回放把窗口数据的增长速度降低了 75%。两组都未测试淘汰机制，存量依然随部署时长线性增长。",
        ),
        "",
    ]


def alignment_cell(inputs, task, shift, seeds=(0, 1, 2)):
    """Average within each physical state, then across states, not over duplicated frames."""
    import numpy as np
    from paired_intervals import interval_rng, mean_interval

    record = json.loads((inputs / f"readout/{task}/{shift}.json").read_text())
    assert record["task"] == task and record["shift"] == shift and record["steps"] == [5, 10]
    assert set(record["adapted"]) == {str(k) for k in seeds}
    context = []
    for i in range(3):
        bank = json.loads((inputs / f"rank/{task}/{shift}/run{i}/ranking.json").read_text())
        assert bank["complete"] and bank["config"]["trained_episodes"] == 16
        context.extend((x["seed"], x["context_sha"]) for x in bank["states"])
    rows = record["states"]
    assert context == [(r["seed"], r["context_sha"]) for r in rows]
    assert len(set(context)) == len(rows) == record["starts"] == 96
    for i in seeds:
        file = inputs / f"formal/{task}/{shift}/full/run{i}/result.json"
        src = json.loads(file.read_text())
        assert src["complete"] and (src["episode"], src["updates"]) == (500, 250)
        assert src["initial"] == record["initial"] and src["final"] == record["adapted"][str(i)]
        assert src["initial"]["reward"] == src["final"]["reward"]
    truth = np.array([r["actual"] for r in rows])
    before = np.array([r["frozen"] for r in rows])
    after = np.array([[r[f"full-{k}"] for r in rows] for k in seeds])
    assert truth.shape == before.shape == (96, 2) and after.shape == (len(seeds), 96, 2)
    for x in [truth, before, after]:
        assert np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1.000001
    before_mse = np.square(before - truth).mean(axis=1)
    after_mse = np.square(after - truth).mean(axis=(0, 2))
    difference = (after_mse - before_mse).reshape(3, 32)
    _, n, avg, lo, hi = mean_interval(
        difference, interval_rng(task, shift, "full-visual", "head-mse"), 10000
    )
    assert n == 96
    return float(before_mse.mean()), float(after_mse.mean()), float(avg), float(lo), float(hi)


def head_alignment(args, zh):
    tr = lambda en, cn: cn if zh else en
    table = []
    for t, h, en, cn in SHIFTS:
        if (
            t not in ("two", "reacher", "cube")
            or not (args.inputs / f"readout/{t}/{h}.json").is_file()
        ):
            continue
        before, after, gap, lo, hi = alignment_cell(args.inputs, t, h)
        name = tr(en, cn)
        table.append(
            f"| [{name}](records/readout/{t}/{h}.json) | {before:.6f} | {after:.6f} | {gap:+.6f} [{lo:+.6f}, {hi:+.6f}] |"
        )
    if not table:
        return []
    return [
        tr(
            "## Can the fixed reward head still score a real observation?",
            "## 视觉表征变化后，原来的奖励头还看得准吗？",
        ),
        "",
        tr(
            "We replay the same two initial action blocks at 96 states per shift. Each replay must match the archived hash of all three context frames. We score the two real images at steps 5 and 10 with the same frozen reward head. The only changing input is the image representation from the original model or one of three full-model checkpoints at episode 500. JEPA-TTT keeps its visual representation fixed, so its scores on real images match the frozen reference.",
            "每种扰动重放 96 个状态的前两个动作块。逐一核对三帧上下文的像素摘要，再让同一份冻结奖励头为第 5 步和第 10 步的真实画面打分。输入表征分别来自初始视觉模型和三份全模型更新 500 轮后的权重。JEPA-TTT 保留了原视觉表征，所以在真实画面上与冻结模型的评分一致。",
        ),
        "",
        tr(
            "| Shift | Frozen MSE | Full-model MSE | Increase and 95% interval |",
            "| 扰动 | 冻结评分 MSE | 全模型更新后 MSE | 后者减前者与 95% 区间 |",
        ),
        "|---|---:|---:|---:|",
        *table,
        "",
        tr(
            "We compare each image score with the simulator label, average the squared errors within a state and resample paired states within each pool. Lower is better. The probe isolates the real-image scoring path from future prediction. It cannot attribute the entire change in closed-loop control to reward calibration. These are prefix frames, separate from the candidate-rollout images in the ranking test. [Replay code](../../experiments/v2/readout_check.py)",
            "每幅图像与模拟器给出的真实标签计算平方误差，先在状态内平均，再按候选池对配对状态重采样。越低越好。这个对照把真实画面的评分与未来状态预测分开，但不能把整个闭环控制差距都归因于奖励评分。此处使用起始上下文画面，排序实验使用候选执行过程中的画面。[回放代码](../../experiments/v2/readout_check.py)",
        ),
        "",
    ]


def signed_limit(raw):
    """Keep a tiny nonzero bound visible without printing negative zero."""
    value = float(raw)
    return f"{value:+.2g}" if 0 < abs(value) < 5e-5 else f"{value:+.4f}"


def coverage(tables, zh):
    """Link each method and shift to the largest audited deployment budget."""
    tr = lambda en, cn: cn if zh else en
    names = [
        ("frozen", "Frozen JEPA", "冻结 JEPA"),
        CONTROLS[0],
        ("ada-trainable", "AdaJEPA", "AdaJEPA"),
        ("ppo-ttt", "PPO-TTT", "PPO-TTT"),
        ("fowm", "FOWM", "FOWM"),
        *CONTROLS[1:],
        ("ada-frozen", "AdaJEPA, fixed projection", "AdaJEPA 冻结投影"),
        ("fixed", "PPO, fixed checkpoint", "PPO 固定步数选模"),
    ]
    short = {}
    longer = {}
    for source in ("paired", "archive", "formal", "formal-ppo", "formal-fowm", "ppo-fixed"):
        for row in read(tables / (source + ".csv")):
            t, h = row["task"], row["shift"]
            m = "fixed" if source == "ppo-fixed" else row["method"]
            n = int(row["episodes"])
            if m == "frozen":
                assert source == "archive" and row["n"] == "1" and n == 0
            else:
                if row["n"] != "3":
                    continue
                assert row["seeds"] == "0,1,2"
                episode_local = m in ("ada-trainable", "ada-frozen")
                expected = (
                    (8 if episode_local else 16)
                    if source == "paired"
                    else (100 if episode_local else 500)
                )
                assert n == expected
            if source == "archive":
                if m in ("persistent", "reset"):
                    link = f"../persistence/{h}/{m}/"
                elif m.startswith("ada-"):
                    link = f"../additional/episodic-baseline/{h}/{m[4:]}/"
                elif m in ("sparse", "matched-sparse", "dense"):
                    link = f"../additional/stream-controls/{h}/{m}/"
                elif t == "two":
                    link = f"../two-room-{h}/" + ("frozen/" if m == "frozen" else "")
                else:
                    link = f"../additional/{t}/{h}/" + ("frozen.json" if m == "frozen" else "")
            else:
                link = f"records/{source}/{t}/{h}/"
                if source not in ("formal-ppo", "ppo-fixed"):
                    link += m + "/"
            cells = short if source == "paired" else longer
            assert (t, h, m) not in cells
            cells[t, h, m] = n, link

    heads = tr(
        "Method | Grid | Wave | Phase | Harmonic | Quadratic | Delayed | Action | Contact",
        "方法 | 网格 | 波动 | 相位 | 谐波 | 串扰 | 延迟 | 动作 | 接触",
    )
    rows = []
    for m, en, cn in names:
        row = [tr(en, cn)]
        for t, h, *_ in SHIFTS:
            key = t, h, m
            if key not in longer and key not in short:
                row.append("—")
                continue
            n, link = longer.get(key, short.get(key))
            value = str(n) if n else tr("fixed", "冻结")
            if n == 500:
                value = "**500**"
            row.append(f"[{value}]({link})")
        rows.append("| " + " | ".join(row) + " |")
    return [
        tr("## Which experiments ran for 500 episodes?", "## 哪些实验跑了 500 轮？"),
        "",
        tr(
            "Click a cell to open the records for the largest published budget per seed. Each pair of columns belongs to one task, in order Two-Room, Reacher, Cube and PushT.",
            "每格显示单个种子已公开的最大实验轮数，点数字可看原始记录。每两列对应一项任务，从左至右依次为 Two-Room、Reacher、Cube 和 PushT。",
        ),
        "",
        "| " + heads + " |",
        "|---|" + "---:|" * len(SHIFTS),
        *rows,
        "",
        tr(
            "**500** means a full deployment. **16** means a short run with fewer planning samples. AdaJEPA with trainable or frozen projection resets on each of **100** trials per seed. Frozen JEPA uses one fixed evaluation. The [short-run tables](short.md) also include the eight-trial AdaJEPA controls. Use the same budget when comparing scores.",
            "**500** 为完整部署，**16** 为缩小规划预算的短测。AdaJEPA 的两个单轮版本每个种子独立测试 **100** 次，每次恢复初始参数。冻结 JEPA 只做一组固定评测。[短测表](short.zh-CN.md)还列出 AdaJEPA 每个种子测试 8 次的结果。比较得分时请对齐预算。",
        ),
        "",
    ]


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
            "Unless explicitly marked as a single-run diagnostic, each comparison uses seeds 0, 1 and 2. A dash indicates missing three-run coverage. We keep the interaction horizon fixed within each comparison.",
            "除单独标注的单次诊断外，下表只列已完成种子 0、1、2 的结果。横线表示尚未收齐。每个对照内部保持相同的交互时长。",
        ),
        "",
        *coverage(args.tables, zh),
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
        *component_gaps(args, cells, zh),
        *reacher_section(args.tables / "reacher-errors.csv", zh),
        *replay_storage(args, cells, zh),
        *long_table(args, zh, "grid"),
        *long_table(args, zh, "wave"),
        *head_alignment(args, zh),
        *boundary_test(args, zh),
        tr("## Should AdaJEPA update the visual projection?", "## AdaJEPA 要不要更新视觉投影层？"),
        "",
        tr(
            "Both variants update the last prediction block and normalization. The trainable variant also changes the visual projection. Each of the three runs averages 100 trials, resetting the model at the start of each trial. The difference is trainable minus fixed.",
            "两组都会更新预测器末端的模块和归一化层。可训练组还会更新视觉投影层。每次运行平均 100 次试验，每次试验前恢复离线权重，共三次运行。差值为可训练组减去固定组。",
        ),
        "",
        tr(
            "| Shift | Trainable ± SD | Fixed ± SD | Difference · paired 95% interval | Paper difference |",
            "| 扰动 | 可训练 ± 标准差 | 固定 ± 标准差 | 得分差及配对 95% 区间 | 论文得分差 |",
        ),
        "|---|---:|---:|---:|---:|",
    ]
    anchor = {
        (r["task"], r["shift"]): r
        for r in read(args.tables / "paired-deltas.csv")
        if r["contrast"] == "ada-projection" and r["metric"] == "score"
    }
    paired = []
    for t, h, en, cn in SHIFTS:
        a, b = [cells.get((t, h, k)) for k in ("ada-trainable", "ada-frozen")]
        assert all(int(v["episodes"]) == 100 for v in [a, b] if v)
        delta = "—"
        if a and b:
            v = float(a["best"]) - float(b["best"])
            paired.append((float(a["best"]), float(b["best"])))
            delta = f"{v:+.4f}"
            if (t, h) in anchor:
                row = anchor[t, h]
                assert int(row["state_groups"]) == 3 and int(row["eligible_states"]) == 300
                assert abs(float(row["mean_delta"]) - v) < 1e-7
                delta += f" [{signed_limit(row['conditional_lo'])}, {signed_limit(row['conditional_hi'])}]"
        paper_a, paper_b = ADA_PAPER[h]
        lines.append(f"| {tr(en, cn)} | {pm(a)} | {pm(b)} | {delta} | {paper_a - paper_b:+.4f} |")
    if len(paired) == 8:
        u, v = [sum(x) / len(x) for x in zip(*paired)]
        lines.append(
            f"| **{tr('Mean across shifts', '八项均值')}** | {u:.4f} | {v:.4f} | {u - v:+.4f} | −0.0017 |"
        )
    lines += [
        "",
        tr(
            "We pair the two variants by initial state. Each of the three runs uses a separate set of 100 starts. The 95% intervals resample those pairs within each run 10,000 times. They measure variation across starts given the source weights. Differences use the unrounded reproduction values and the reported means from [Table 5](https://arxiv.org/html/2610.00722v2#S10.SS1).",
            "两组按同一起点逐一配对。每次运行各用 100 个起点，三批起点互不重叠。95% 区间在各批内对配对结果重采样 10,000 次，反映原始权重固定时起点间的波动。实测差值用未舍入数据计算，论文一列根据[表 5](https://arxiv.org/html/2610.00722v2#S10.SS1)的均值计算。",
        ),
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
