"""Verify the complete 3 x 8 x 13 short-run panel and draw endpoint changes."""

from argparse import ArgumentParser
from html import escape
from pathlib import Path
from statistics import mean, stdev
import json
from benchmark_index import SHIFTS

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    ("dense-replay", "JEPA-TTT", "JEPA-TTT"),
    ("sparse-replay", "Sparse replay", "稀疏回放"),
    ("action-only", "Action encoder only", "只训动作编码器"),
    ("correction", "Action correction", "动作补偿"),
    ("full", "Full model + SIGReg", "全模型 + SIGReg"),
    ("sparse", "Sparse stream", "稀疏流"),
    ("matched-sparse", "Matched sparse", "等预算稀疏流"),
    ("dense", "Dense stream", "密集流"),
    ("persistent", "Keep state", "跨轮保留"),
    ("reset", "Reset state", "逐轮重置"),
    ("ada-retained", "AdaJEPA, retained", "AdaJEPA 保留"),
    ("ada-trainable", "AdaJEPA", "AdaJEPA"),
    ("ada-frozen", "AdaJEPA, fixed projection", "AdaJEPA 冻结投影"),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def trial_table(inputs):
    cells = {}
    for task, shift, _, _ in SHIFTS:
        path = inputs / "paired" / task / shift
        original = read(path / "frozen.json")
        spec = original["spec"]
        assert (spec["task"], spec["shift"]) == (task, shift)
        assert (spec["samples"], spec["elites"], spec["iterations"], spec["n"]) == (32, 4, 3, 8)
        ref = original["eval"]
        assert [r["seed"] for r in ref["episodes"]] == list(range(1000000, 1000008))
        cells[(task, shift, "frozen")] = dict(
            mean=ref["mean"], sd=None, hit=ref["success_rate"], delta=None, updates=0
        )
        for mode, _, _ in MODELS:
            scores = []
            hits = []
            updates = []
            local = mode in ("ada-frozen", "ada-trainable")
            for seed in range(3):
                d = read(path / mode / f"run{seed}" / "result.json")
                c = d["config"]
                assert d["complete"] and (c["task"], c["shift"], c["mode"], c["seed"]) == (
                    task,
                    shift,
                    mode,
                    seed,
                )
                assert all(d["initial"][k] == h for k, h in spec["hashes"].items())
                assert (c["samples"], c["elites"], c["iterations"], c["eval_n"]) == (32, 4, 3, 8)
                assert d["episode"] == (8 if local else 16)
                assert len(d["online"]) == d["episode"]
                if local:
                    obs = d["episodic"]
                    assert [r["seed"] for r in obs["episodes"]] == list(
                        range(1000000 + 10000 * seed, 1000008 + 10000 * seed)
                    )
                else:
                    assert [v["episode"] for v in d["checkpoints"]] == [0, 16]
                    assert d["checkpoints"][0]["eval"] == ref
                    obs = d["checkpoints"][-1]["eval"]
                    assert [r["seed"] for r in obs["episodes"]] == list(range(1000000, 1000008))
                scores.append(mean(r["score"] for r in obs["episodes"]))
                hits.append(mean(float(r["success"]) for r in obs["episodes"]))
                updates.append(d["updates"])
            if mode in [x[0] for x in MODELS[:5]]:
                assert updates == [70 if task == "pusht" else 8] * 3
            cells[(task, shift, mode)] = dict(
                mean=mean(scores),
                sd=stdev(scores),
                hit=mean(hits),
                delta=None if local else mean(scores) - ref["mean"],
                updates=mean(updates),
            )
    return cells


def draw(cells, zh):
    tr = lambda en, cn: cn if zh else en
    labels = (
        [("网格", "波动"), ("关节相位", "谐波"), ("串扰", "延迟"), ("动作旋转", "接触旋转")]
        if zh
        else [
            ("Grid", "Wave"),
            ("Phase", "Harmonic"),
            ("Crosstalk", "Delay"),
            ("Action", "Contact"),
        ]
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="580" viewBox="0 0 1240 580" role="img">',
        '<rect width="1240" height="580" rx="18" fill="#f6fafb"/>',
        '<g font-family="Arial, DejaVu Sans, Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
    ]

    def label(x, y, s, size=19, color="#152c3e", anchor="middle", weight=600):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{weight}">{escape(s)}</text>'
        )

    title = tr("Score change after 16 deployment episodes", "部署 16 轮后，得分改变了多少？")
    label(30, 49, title, 29, anchor="start", weight=700)
    label(942, 48, tr("Lower", "下降"), 20, "#aa4020")
    label(1046, 48, tr("Zero", "持平"), 20, "#445866")
    label(1152, 48, tr("Higher", "提高"), 20, "#006a55")
    for group, t in enumerate(["Two-Room", "Reacher", "Cube", "PushT"]):
        label(369 + 242 * group, 101, t, 23)
        for j, name in enumerate(labels[group]):
            label(308 + group * 242 + j * 121, 135, name, 17, "#405b6b")
    for i, (m, en, cn) in enumerate(MODELS[:5]):
        label(27, 193 + 68 * i, tr(en, cn), 18, anchor="start")
        for j, (task, shift, *_) in enumerate(SHIFTS):
            v = cells[task, shift, m]["delta"]
            x, y = 251 + 121 * j, 155 + 68 * i
            target = (8, 119, 96) if v >= 0 else (176, 63, 30)
            u = min(1, abs(v) / 0.35) ** 0.66
            rgb = [round(237 + (c - 237) * u) for c in target]
            fill = "#%02x%02x%02x" % tuple(rgb)

            def lum(c):
                v = c / 255
                return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

            light = sum(k * lum(t) for k, t in zip([0.2126, 0.7152, 0.0722], rgb))
            ink = "#ffffff" if light < 0.19 else "#091b2b"
            parts.append(f'<rect x="{x}" y="{y}" width="114" height="60" rx="8" fill="{fill}"/>')
            label(x + 57, y + 38, f"{v:+.3f}" if abs(v) >= 0.0005 else "0.000", 20, ink)
    label(
        27,
        528,
        tr(
            "Change from the frozen score · 3 runs · 8 evaluation starts per shift",
            "相对冻结得分的变化 · 每组 3 次独立部署 · 每次评测 8 个固定起点",
        ),
        19,
        anchor="start",
    )
    label(
        27,
        556,
        tr(
            "8 updates per run on Two-Room, Reacher and Cube · 70 on PushT · color saturates at ±0.35",
            "每次部署更新 8 次，PushT 为 70 次 · 颜色在 ±0.35 处饱和",
        ),
        17,
        "#405b6b",
        anchor="start",
        weight=500,
    )
    return "\n".join(parts + ["</g>", "</svg>", ""])


def render_md(cells, zh):
    tr = lambda en, cn: cn if zh else en
    lines = [
        tr("# Short-budget controls", "# 缩短预算的机制对照"),
        "",
        tr(
            "[简体中文](short.zh-CN.md) · [Raw trials](records/paired/) · [CSV](tables/paired.csv) · [Full-budget comparisons](benchmarks.md)",
            "[English](short.md) · [逐次记录](records/paired/) · [CSV](tables/paired.csv) · [完整预算对照](benchmarks.zh-CN.md)",
        ),
        "",
        tr(
            "The planner proposes 32 candidates, retains four elites and refits three times. Each non-episodic run trains for 16 deployment episodes and uses eight fixed evaluation starts. This is a small-sample test of early adaptation. Its endpoints cannot establish a 500-episode ranking.",
            "规划器每轮采样 32 个候选，保留 4 个精英，迭代 3 轮。持续学习方法部署 16 轮，在相同的 8 个起点测试。这组小样本只用于观察早期适应，不能据此判断 500 轮后的排名。",
        ),
        "",
        "![Δ score](../../docs/media/v2-short-" + ("zh" if zh else "en") + ".svg)",
        "",
        tr(
            "The figure compares five methods with identical update counts per task. The common frozen planner uses the same reduced search budget. Each controller collects its own interactions. The columns use terminal task score except for PushT, where score means peak coverage.",
            "图中五种方法在同一任务内的更新次数相同，冻结参照也采用同一规划预算。各模型通过自己的动作采集经验。PushT 使用峰值覆盖率，其余三项任务使用终点得分。",
        ),
        "",
    ]
    for i in range(0, 8, 2):
        cols = SHIFTS[i : i + 2]
        names = [tr(en, cn) for _, _, en, cn in cols]
        lines.extend(
            [
                "## " + names[0].split(" · ")[0],
                "",
                "| "
                + tr("Controller", "方法")
                + " | "
                + tr("Updates", "更新次数")
                + " | "
                + names[0]
                + " | "
                + names[1]
                + " |",
                "|---|---:|---:|---:|",
            ]
        )
        for mode, en, cn in [("frozen", "Frozen JEPA", "冻结 JEPA")] + MODELS:
            vals = []
            steps = []
            for task, shift, *_ in cols:
                cell = cells[task, shift, mode]
                url = f"records/paired/{task}/{shift}/" + (
                    mode + "/" if mode != "frozen" else "frozen.json"
                )
                val = f"{cell['mean']:.3f}"
                if cell["sd"] is not None:
                    val += f" ± {cell['sd']:.3f}"
                vals.append(f"[{val}]({url})")
                steps.append(cell["updates"])
            u = (
                tr("varies", "随终止变化")
                if mode in ("ada-frozen", "ada-trainable")
                else str(int(steps[0]))
            )
            lines.append(f"| {tr(en, cn)} | {u} | {vals[0]} | {vals[1]} |")
        lines.append("")
    lines.extend(
        [
            tr(
                "Entries give the mean and sample standard deviation across three runs. The two episodic AdaJEPA variants use eight independent trials per seed and reset weights before each trial. Their starting seeds differ across runs. They are excluded from the paired change figure.",
                "表内为三次运行的均值和样本标准差。逐轮重置的两种 AdaJEPA 每个种子各试验 8 次，每次恢复初始权重。它们的起点随种子变化，因此没有放进配对变化图。",
            ),
            "",
            tr(
                "The [PushT action-rotation audit](../pusht-diagnostics/) shows why some candidates cannot be distinguished once the pusher leaves the camera.",
                "[PushT 动作旋转诊断](../pusht-diagnostics/)解释了推杆离开画面后，大量候选为什么无法区分。",
            ),
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    data = trial_table(args.inputs)
    for folder in ("docs/media", "results/v2"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    for zh in (True, False):
        suffix = "zh" if zh else "en"
        (args.out / "docs/media" / f"v2-short-{suffix}.svg").write_text(
            draw(data, zh), encoding="utf-8"
        )
        (args.out / "results/v2" / ("short.zh-CN.md" if zh else "short.md")).write_text(
            render_md(data, zh), encoding="utf-8"
        )
    print("Verified 312 short runs and eight frozen references.")
