"""Compare the Two-Room shifted-data references with the online deployments.

The paper's comparison uses the best *mean* checkpoint. We also include
episode 500, which does not use the held-out scores to choose a checkpoint.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = list(range(1_000_000, 1_000_100))
PAPER = {"grid": 0.8021, "wave": 0.7993}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def observations(value):
    eps = value["episodes"]
    assert eps["seeds"] == SEEDS
    score = np.array(eps["end_score"], float)
    hits = np.array(eps["success"], int)
    steps = np.asarray(eps["steps"])
    peak = np.array(eps["peak_score"], float)
    assert score.shape == hits.shape == steps.shape == peak.shape == (100,)
    assert 0 <= score.min() <= score.max() <= 1.000001
    assert np.isfinite(peak).all() and (peak + 1e-7 >= score).all()
    assert set(eps["success"]) <= {0, 1}
    assert 1 <= steps.min() <= steps.max() <= 50
    for data, key in [(score, "mean_end"), (hits, "success_rate"), (peak, "mean_peak")]:
        assert abs(float(data.mean()) - value[key]) < 1e-7
    return score, hits


def archived(shift):
    base = ROOT / "results" / ("two-room-" + shift)
    frozen = observations(read(base / "frozen/frozen.json")[shift])
    trials = []
    for seed in range(3):
        d = read(base / f"run{seed}" / "ttt.json")
        assert d["config"]["run"] == seed
        points = d["checkpoints"]
        assert [p["episode"] for p in points] == list(range(0, 501, 50))
        curve = [observations(p["eval"]) for p in points]
        np.testing.assert_allclose(curve[0], frozen, rtol=0, atol=1e-7)
        assert points[-1]["updates"] == 250
        trials.append(curve)
    # deployment, checkpoint, score or hit, evaluation start
    values = np.array(trials)
    assert values.shape == (3, 11, 2, 100)
    idx = int(np.argmax(values[:, 1:, 0].mean(axis=(0, 2)))) + 1
    return np.array(frozen), values[:, idx].mean(0), values[:, -1].mean(0), idx * 50


def validate(d, shift):
    info, check = d["collection"], d["check"]
    assert d["task"] == "two" and d["shift"] == info["shift"] == shift
    assert (info["episodes"], info["first_seed"], info["last_seed"], info["limit"]) == (
        3000,
        100000,
        102999,
        100,
    )
    assert info["expert_seed"] == 170041
    assert check["data_sha256"] == info["data_sha256"] and check["replayed"] == 40
    assert 0 < check["states"] <= 4000 and 0 < info["windows"] < info["rows"] <= 300000
    assert d["pretraining"]["epoch"] == 20 and np.isfinite(d["pretraining"]["val_pred_mse"])
    assert 0 <= d["reward_mse"] <= 1 and 1 <= d["reward_epoch"] <= 100
    assert all(
        len(x) == 64 and int(x, 16) > 0
        for x in (d["model_sha256"], d["head_sha256"], info["data_sha256"])
    )
    return np.array(observations(d["eval"]))


def compare(d, shift):
    direct = validate(d, shift)
    frozen, peak, final, ep = archived(shift)
    # All three runs appear together whenever a particular start is drawn.
    gap = direct[0] - final[0]
    boot = np.random.default_rng(240750).choice(gap, size=(10000, 100)).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    err = 1.96 * direct[0].std(ddof=1) / math.sqrt(len(SEEDS))
    agg = dict(
        epoch=ep,
        direct_mean=direct[0].mean(),
        err=err,
        delta=gap.mean(),
        lo=lo,
        hi=hi,
        diff_peak=direct[0].mean() - peak[0].mean(),
    )
    rows = []
    for i, seed in enumerate(SEEDS):
        rows.append(
            dict(
                shift=shift,
                start=seed,
                frozen_score=frozen[0, i],
                frozen_hit=int(frozen[1, i]),
                online_best_episode=ep,
                online_best_score=peak[0, i],
                online_best_hit_rate=peak[1, i],
                online_final_score=final[0, i],
                online_final_hit_rate=final[1, i],
                retrained_score=direct[0, i],
                retrained_hit=int(direct[1, i]),
                retrained_minus_final=gap[i],
            )
        )
    return agg, rows


def projection_summary(d, shift, epoch):
    assert (d["shift"], d["epoch"]) == (shift, epoch)
    assert d["disjoint_trajectories"] and d["parameters_unchanged"]
    assert d["calibration_count"] == 1024 and d["inspection_count"] == 384
    for k in ["model_sha", "data_sha", "calibration_sha", "inspection_sha"]:
        assert len(d[k]) == 64 and int(d[k], 16) > 0
    assert len(d["rows"]) == 15
    cols = []
    for mode in ["stored", "center_only", "variance_only", "training_only", "inspection_batch"]:
        rows = [r for r in d["rows"] if r["mode"] == mode]
        assert [r["batch"] for r in rows] == [0, 1, 2]
        err = np.asarray([r["mse"] for r in rows])
        ms = np.mean([r["target_rms"] ** 2 for r in rows])
        assert np.isfinite(err).all() and (err >= 0).all() and np.isfinite(ms) and ms > 0
        cols.append(
            dict(
                shift=shift,
                epoch=epoch,
                mode=mode,
                mean_mse=err.mean(),
                target_rms=math.sqrt(ms),
                relative_mse=err.mean() / ms,
            )
        )
    return cols


def projection_note(measures, zh):
    if not measures:
        return []
    tr = lambda en, cn: cn if zh else en
    lines = [
        "",
        tr("## Validation check · visual normalization", "## 验证检查 · 视觉投影层的归一化"),
        "",
        tr(
            "We investigated a large early validation error on copies of the offline models. We kept the learned weights fixed and changed only the mean or variance used by the visual projection's batch normalization. The original evaluation and reward-head fitting always used the stored statistics.",
            "离线训练早期的验证误差很高。我们在模型副本上固定全部学习权重，只改变视觉投影层做批归一化时使用的均值或方差。正式任务评测和奖励头拟合全程使用原来保存的统计量。",
        ),
        "",
        tr(
            "For each checkpoint, 1,024 training windows provide the replacement statistics. We inspect the same 384 validation windows using the four settings below. The two sets come from different trajectories. Pretraining itself uses an overlapping window split. The intermediate checkpoints were available after resuming the runs and occur at different epochs.",
            "每个检查点用 1,024 个训练窗口重算统计量，在同一批 384 个验证窗口上分别测四种设置。重算与抽查所用轨迹互不重叠，但原始预训练依然按可重叠窗口划分数据。中途检查点取自恢复训练后的可用快照，两种扰动的轮次不同。",
        ),
        "",
        tr(
            "| Shift | Epoch | Stored MSE | Replace mean | Replace variance | Replace both | Target RMS, stored → both |",
            "| 扰动 | Epoch | 原统计量 MSE | 仅换均值 | 仅换方差 | 两者都换 | 目标表征均方根，原始 → 两者都换 |",
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for shift, epoch in dict.fromkeys((x["shift"], x["epoch"]) for x in measures):
        a = [x for x in measures if x["shift"] == shift and x["epoch"] == epoch]
        name = (
            tr("Grid rotation", "网格旋转") if shift == "grid" else tr("Spatial wave", "空间波动")
        )
        vals = " | ".join(f"{row['mean_mse']:.5f}" for row in a[:4])
        lines.append(
            f"| [{name}](records/reference-two/{shift}/normalization-{epoch}.json) | {epoch} | {vals} | {a[0]['target_rms']:.4f} → {a[3]['target_rms']:.4f} |"
        )
    lines += [
        "",
        tr(
            "A change in representation scale changes the raw error. These probes cannot establish that a controller improves. The [CSV](tables/reference-normalization.csv) also reports error divided by mean target energy. The inspection-batch setting uses evaluation features and is diagnostic only.",
            "表征尺度变化会影响原始误差，不能据此断言控制能力提高。[CSV](tables/reference-normalization.csv)还列出误差除以目标均方值后的结果。使用当前验证批次统计量的设置仅作诊断。",
        ),
    ]
    return lines


def render(data, zh):
    tr = lambda en, cn: cn if zh else en
    lines = [
        tr(
            "# Two-Room · learning with access to the changed environment",
            "# Two-Room · 如果能在变化后的环境里从头训练呢？",
        ),
        "",
        tr(
            "[简体中文](reference.zh-CN.md) · [All paired starts](tables/reference-starts.csv) · [Training commands](../../experiments/v2/#offline-two-room-references) · [Main benchmark](benchmarks.md)",
            "[English](reference.md) · [全部配对起点](tables/reference-starts.csv) · [训练命令](../../experiments/v2/#offline-two-room-references) · [主基线](benchmarks.zh-CN.md)",
        ),
        "",
        tr(
            "For each shift, one new world model sees 3,000 shifted episodes during 20 epochs of offline training. Its new reward head learns from labels in that environment. JEPA-TTT starts from an original-dynamics model and sees 500 shifted episodes per deployment. It keeps the encoder and reward head fixed. This comparison changes data volume, training schedule and which components learn, so the offline result is only a reference.",
            "每种扰动下，重新采集 3,000 条新环境轨迹，从头训练一份世界模型 20 个 epoch，再用对应任务分数拟合新的奖励头。JEPA-TTT 从原环境模型出发，每次部署接触 500 轮新动力学，视觉编码器和奖励头一直冻结。两条路线的数据量、训练过程和可训练模块都有差别，离线结果只作为参照。",
        ),
        "",
        tr(
            "We evaluate all controllers on the same 100 held-out starts. The online rows average three deployments. Following [Table 10](https://arxiv.org/html/2610.00722v2#S12.SS4), the best checkpoint maximizes the three-run mean over episodes 50–500. The last checkpoint gives a second comparison without choosing the evaluation round from the scores.",
            "两条路线使用同样的 100 个留出起点。在线组按三个部署种子取平均。按[论文表 10](https://arxiv.org/html/2610.00722v2#S12.SS4)的口径，最高分取第 50 至 500 轮之间三次部署平均分最高的评测点。另列第 500 轮，便于查看不经过选模的最终结果。",
        ),
        "",
    ]
    for shift, (d, s, rows) in data.items():
        info = d["collection"]
        title = (
            tr("Grid rotation", "网格旋转") if shift == "grid" else tr("Spatial wave", "空间波动")
        )
        labels = [
            (tr("Original dynamics, frozen", "原环境训练，冻结"), "frozen_score", "frozen_hit"),
            (
                tr(
                    f"JEPA-TTT at its peak, episode {s['epoch']}",
                    f"JEPA-TTT 最高均分，第 {s['epoch']} 轮",
                ),
                "online_best_score",
                "online_best_hit_rate",
            ),
            (
                tr("JEPA-TTT at 500", "JEPA-TTT 第 500 轮"),
                "online_final_score",
                "online_final_hit_rate",
            ),
            (
                tr("Trained offline under the shift", "在扰动环境中离线训练"),
                "retrained_score",
                "retrained_hit",
            ),
        ]
        lines.extend(
            [
                "## " + title,
                "",
                tr("| Training | Mean score | Goal hits |", "| 训练方式 | 平均终点得分 | 命中率 |"),
                "|---|---:|---:|",
            ]
        )
        for label, sk, hk in labels:
            lines.append(
                f"| {label} | {np.mean([r[sk] for r in rows]):.4f} | {np.mean([r[hk] for r in rows]):.1%} |"
            )
        interval = f"[{s['direct_mean'] - s['err']:.4f}, {s['direct_mean'] + s['err']:.4f}]"
        ci = f"[{s['lo']:+.4f}, {s['hi']:+.4f}]"
        lines.extend(
            [
                "",
                tr(
                    f"The paper’s offline score was {PAPER[shift]:.4f}. Our independent estimate is {s['direct_mean']:.4f} with a normal-approximation 95% interval of {interval} over starts. It differs from the best online score by {s['diff_peak']:+.4f} and from the final online score by {s['delta']:+.4f} (paired 95% interval {ci}).",
                    f"论文的离线参照为 {PAPER[shift]:.4f}。本次实测为 {s['direct_mean']:.4f}，按起点做正态近似得到 95% 区间 {interval}。离线参照减去在线最高均分为 {s['diff_peak']:+.4f}，减去在线最终得分为 {s['delta']:+.4f}（配对 95% 区间 {ci}）。",
                ),
                "",
                tr(
                    f"[Collection and evaluation log](records/reference-two/{shift}/reference.json) · {info['rows']:,} observation rows · {info['windows']:,} training windows · {d['check']['states']:,} states checked by replay",
                    f"[采集与评测记录](records/reference-two/{shift}/reference.json) · {info['rows']:,} 行观测 · {info['windows']:,} 个训练窗口 · 回放核对了 {d['check']['states']:,} 个状态",
                ),
                "",
            ]
        )
    lines.append(
        tr(
            "We cap the noisy expert trajectories at 100 steps and independently replay 40 episodes per shift. For the paired interval we resample 100 starts with replacement 10,000 times. The intervals describe variation across starts for these particular model weights. Each offline reference uses a single training seed.",
            "带噪声的采集策略每条轨迹最多走 100 步，每种扰动独立重放 40 条轨迹。配对区间按 100 个起点有放回重采样 10,000 次得到。每项离线参照只有一个训练种子，区间只反映给定模型下起点间的波动。",
        )
    )
    return "\n".join(lines) + "\n"


def main(args):
    data = {}
    all_rows = []
    measures = []
    for h in PAPER:
        path = args.inputs / "reference-two" / h / "reference.json"
        if not path.is_file():
            continue
        d = read(path)
        summary, rows = compare(d, h)
        all_rows.extend(rows)
        data[h] = (d, summary, rows)
        early = 9 if h == "grid" else 1
        files = [path.parent / f"normalization-{k}.json" for k in [early, 20]]
        if all(f.exists() for f in files):
            snapshots = list(map(read, files))
            for key in ("data_sha", "calibration_sha", "inspection_sha"):
                assert snapshots[0][key] == snapshots[1][key]
            assert snapshots[0]["data_sha"] == d["collection"]["data_sha256"]
            assert snapshots[0]["model_sha"] != snapshots[1]["model_sha"]
            for ep, probe in zip([early, 20], snapshots):
                measures.extend(projection_summary(probe, h, ep))
    if not data:
        return
    out = args.out
    (out / "tables").mkdir(exist_ok=True, parents=True)
    with (out / "tables/reference-starts.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    if measures:
        with (out / "tables/reference-normalization.csv").open(
            "w", encoding="utf8", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(measures[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(measures)
    for zh in [False, True]:
        body = render(data, zh)
        if measures:
            body += "\n".join(projection_note(measures, zh)) + "\n"
        (out / ("reference.zh-CN.md" if zh else "reference.md")).write_text(body, encoding="utf8")
    print(f"Verified {len(all_rows)} paired starts under shifted offline training.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    p.add_argument("--out", type=Path, default=ROOT / "results/v2")
    main(p.parse_args())
