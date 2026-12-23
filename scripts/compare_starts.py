"""Reconcile all 800 paired starts and report goal transitions at episode 500."""

from argparse import ArgumentParser
import csv
from html import escape
import json
from pathlib import Path

import numpy as np
from benchmark_index import SHIFTS, read
from paired_intervals import read_curve

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-6
SEEDS = list(range(1000000, 1000100))


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def scores(task, shift):
    base = ROOT / "results"
    if task == "two":
        path = base / ("two-room-" + shift)
        raw = load(path / "frozen/frozen.json")[shift]["episodes"]
        assert raw["seeds"] == SEEDS
        frozen = np.array(raw["end_score"], float)
        before = np.array(raw["success"], int)
    else:
        path = base / "additional" / task / shift
        raw = load(path / "frozen.json")["evaluations"][shift]["episodes"]
        assert [r["seed"] for r in raw] == SEEDS
        frozen = np.array([r["score"] for r in raw], float)
        before = np.array([r["success"] for r in raw], int)
    runs = []
    for seed in range(3):
        file = path / f"run{seed}/ttt.json"
        series = read_curve(file, task)
        assert series is not None
        initial = load(file)["checkpoints"][0]["eval"]["episodes"]
        if task == "two":
            values = initial["end_score"]
            hits = initial["success"]
        else:
            values = [r["score"] for r in initial]
            hits = [r["success"] for r in initial]
        np.testing.assert_allclose(values, frozen, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(hits, before)
        runs.append(series)
    final = np.array([v["score"] for v in runs])
    after = np.array([v["goal_hit"] for v in runs], int)
    delta = final - frozen
    avg = delta.mean(0)
    better = int((avg > EPS).sum())
    worse = int((avg < -EPS).sum())
    new = int((after > before).sum())
    lost = int((after < before).sum())
    assert new - lost == int(after.sum() - 3 * before.sum())
    boot = np.random.default_rng(20261223).choice(avg, (10000, 100), replace=True).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    stats = dict(
        mean=avg.mean(),
        lo=lo,
        hi=hi,
        median=np.median(avg),
        better=better,
        worse=worse,
        tied=len(avg) - better - worse,
        robust=int((delta.min(0) > EPS).sum()),
        new=new,
        lost=lost,
        before=int(before.sum()),
        after=int(after.sum()),
    )
    entries = []
    for i, start in enumerate(SEEDS):
        row = dict(
            task=task,
            shift=shift,
            start=start,
            frozen=frozen[i],
            frozen_hit=before[i],
            mean_delta=avg[i],
            all_improved=int(delta[:, i].min() > EPS),
        )
        for j in range(3):
            row[f"score_{j}"] = final[j, i]
            row[f"hit_{j}"] = after[j, i]
        entries.append(row)
    return stats, entries


def heatmap(data, zh):
    def tr(en, cn):
        return cn if zh else en

    name = tr("Where did adaptation help?", "哪些起点在适应后得分提高？")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 595" width="1220" height="595" role="img" aria-labelledby="title">',
        f'<title id="title">{name}</title>',
        '<rect width="1220" height="595" rx="18" fill="#f5f8f8"/>',
        '<g font-family="Arial, DejaVu Sans, Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
    ]

    def text(x, y, t, size=18, c="#142f40", bold=550, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" fill="{c}">{escape(str(t))}</text>'
        )

    def color(value):
        if abs(value) <= EPS:
            return "#d9e2e6"
        target = (0, 110, 91) if value > 0 else (172, 62, 24)
        scale = 0.12 + 0.88 * min(abs(value) / 0.5, 1) ** 0.70
        return "#%02x%02x%02x" % tuple(round(240 + (t - 240) * scale) for t in target)

    text(28, 45, name, 29, bold=700)
    for k, v in enumerate([-0.5, -0.25, 0, 0.25, 0.5]):
        x = 741 + k * 92
        lines.append(f'<rect x="{x}" y="21" width="23" height="23" rx="4" fill="{color(v)}"/>')
        text(x + 30, 40, f"{v:+.2f}" if v else "0", 16)
    text(28, 89, tr("Task and shift", "任务与扰动"), 18, "#395663", 650)
    text(
        266,
        89,
        tr(
            "One column per start   /   same order across rows",
            "每列一个起点编号   /   各行按相同编号排列",
        ),
        18,
        "#395663",
        650,
    )
    text(1120, 89, tr("Up / Tie / Down", "提高 / 持平 / 降低"), 17, "#395663", 650, "middle")
    for j, (t, h, en, cn) in enumerate(SHIFTS):
        stats, entries = data[t, h]
        y = 105 + 51 * j
        text(28, y + 25, tr(en, cn), 17, bold=650)
        for i, r in enumerate(entries):
            x = 266 + 7.25 * i + 3 * (i // 10)
            c = color(r["mean_delta"])
            lines.append(
                f'<rect x="{x}" y="{y}" width="6.8" height="37" rx="1.3" fill="{c}"><title>{r["start"]}   {r["mean_delta"]:+.4f}</title></rect>'
            )
        text(
            1120,
            y + 25,
            f"{stats['better']} / {stats['tied']} / {stats['worse']}",
            18,
            bold=650,
            anchor="middle",
        )
    text(
        28,
        538,
        tr(
            "Each cell shows the episode-500 score minus the frozen score, averaged over three deployments.",
            "每格是三次部署在第 500 轮的平均分减去冻结得分。青绿色为提高，橙色为降低。",
        ),
        19,
        bold=600,
    )
    text(
        28,
        571,
        tr(
            "Starts 1,000,000–1,000,099. Ties are within 0.000001. Color saturates at ±0.50.",
            "起点编号 1000000 至 1000099。分差绝对值不超过 0.000001 计为持平。颜色在 ±0.50 处饱和。",
        ),
        17,
        "#3b5664",
    )
    return "\n".join(lines + ["</g>", "</svg>", ""])


def report(data, zh):
    def tr(en, cn):
        return cn if zh else en

    lines = [
        tr("# Did the same starts improve?", "# 同一个起点，适应后有多少改善？"),
        "",
        tr(
            "[简体中文](starts.zh-CN.md) · [All 800 paired starts](tables/starts.csv) · [Main benchmark](benchmarks.md)",
            "[English](starts.md) · [全部 800 组起点记录](tables/starts.csv) · [主基线](benchmarks.zh-CN.md)",
        ),
        "",
        tr(
            "For each shift we verified that all three initial JEPA-TTT evaluations matched the frozen reference start by start. The comparison uses the final checkpoint at episode 500. Each cell averages the three deployments for one fixed evaluation seed.",
            "对每种扰动，先逐个起点核对三次 JEPA-TTT 的初始评测是否与冻结参照一致。下图固定看第 500 轮。每格只对应一个起点，取三次独立部署的平均变化。",
        ),
        "",
        "![Score changes](../../docs/media/v2-starts-" + ("zh" if zh else "en") + ".svg)",
        "",
        tr("## Task score", "## 任务得分"),
        "",
        tr(
            "| Shift | Mean change | 95% interval | Median | Improved in all 3 runs |",
            "| 扰动 | 平均变化 | 95% 区间 | 中位数 | 三次都提高的起点 |",
        ),
        "|---|---:|---:|---:|---:|",
    ]
    for t, h, en, cn in SHIFTS:
        s = data[t, h][0]
        lines.append(
            f"| {tr(en, cn)} | {s['mean']:+.3f} | [{s['lo']:+.3f}, {s['hi']:+.3f}] | {s['median']:+.3f} | {s['robust']}/100 |"
        )
    lines += [
        "",
        tr(
            "Three-run means can hide reversals. The last column requires an improvement above 10⁻⁶ for every deployment. The 95% intervals resample starts 10,000 times, keeping each start’s three evaluations together. They are conditional on these checkpoints, with no adjustment for multiple comparisons.",
            "三次平均值可能掩盖个别退步。最后一列要求三次部署在同一起点上都提高超过 10⁻⁶。95% 区间按起点重采样 10,000 次，同一起点的三次评测始终一起抽取。区间只反映给定权重下的起点波动，未做多重比较校正。",
        ),
        "",
        tr("## Crossing the goal threshold", "## 是否真正达标？"),
        "",
        tr(
            "Count each deployment separately. One frozen evaluation is shared across the three deployments. A new hit means the frozen model failed at this start and an adapted model succeeded. A lost hit means the reverse. The 300 comparisons reuse 100 starts.",
            "每个起点只评测一次冻结模型，再与三个适应后的模型分别配对。新增达标指冻结时失败、适应后成功。失去达标指冻结时成功、适应后失败。300 次配对共用 100 个起点。",
        ),
        "",
        tr(
            "| Shift | Frozen hits | Episode-500 hits | Newly reached | Lost |",
            "| 扰动 | 冻结达标 | 第 500 轮达标 | 新增达标 | 失去达标 |",
        ),
        "|---|---:|---:|---:|---:|",
    ]
    for t, h, en, cn in SHIFTS:
        s = data[t, h][0]
        lines.append(
            f"| {tr(en, cn)} | {s['before']}/100 | {s['after']}/300 | {s['new']} | {s['lost']} |"
        )
    a = data["pusht", "contact"][0]
    b = data["reacher", "joint-phase"][0]
    lines += [
        "",
        tr(
            f"PushT contact rotation illustrates the difference. Peak coverage improved on {a['better']} of 100 starts on average, but only {a['after']} of 300 evaluations reached the 95% coverage threshold. On Reacher joint phase, {b['new']} new hits and {b['lost']} lost hits occurred together.",
            f"以 PushT 接触旋转为例，{a['better']} 个起点的平均峰值覆盖率提高，但 300 次评测里只有 {a['after']} 次达到 95% 覆盖率。Reacher 关节相位同时出现了 {b['new']} 次新增达标和 {b['lost']} 次失去达标。",
        ),
        "",
        tr(
            "[Scoring and validation code](../../scripts/compare_starts.py) · [Paired comparisons against other methods](tables/paired-deltas.csv)",
            "[统计与核验代码](../../scripts/compare_starts.py) · [与其他方法的配对差值](tables/paired-deltas.csv)",
        ),
    ]
    return "\n".join(lines) + "\n"


def main(args):
    media = args.out / "docs/media"
    result = args.out / "results/v2"
    tables = result / "tables"
    for p in [media, tables]:
        p.mkdir(parents=True, exist_ok=True)
    data = {(t, h): scores(t, h) for t, h, *_ in SHIFTS}
    items = [r for _, rows in data.values() for r in rows]
    assert len(items) == 800
    for r in read(tables / "archive.csv"):
        if r["method"] != "dense-replay":
            continue
        s, rows = data[r["task"], r["shift"]]
        expected = np.mean([z["frozen"] for z in rows]) + s["mean"]
        assert (
            abs(float(r["final"]) - expected) < 1e-7
            and abs(float(r["hit_final"]) - s["after"] / 300) < 1e-8
        )
    with (tables / "starts.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(items)
    for zh in [False, True]:
        (media / ("v2-starts-zh.svg" if zh else "v2-starts-en.svg")).write_text(
            heatmap(data, zh), encoding="utf8"
        )
        (result / ("starts.zh-CN.md" if zh else "starts.md")).write_text(
            report(data, zh), encoding="utf8"
        )
    print("Confirmed 800 frozen starts and 2,400 paired endpoint evaluations.")


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT)
    main(ap.parse_args())
