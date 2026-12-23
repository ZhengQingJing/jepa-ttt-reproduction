"""Render the two-room comparison from audited scores, with no plot dependencies."""

import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#007c68", "#7755ba", "#b85420", "#1b6caa")


def draw(tables, language):
    def tr(en, zh):
        return zh if language == "zh" else en

    runs = []
    for folder in ("archive", "formal-ppo"):
        runs += json.loads((tables / (folder + "-runs.json")).read_text())
    fowm = tables / "formal-fowm-runs.json"
    if fowm.is_file():
        runs += json.loads(fowm.read_text())
    modes = ["dense-replay", "ppo-ttt", "frozen"]
    paired_fowm = all(
        sorted(
            r["seed"]
            for r in runs
            if (r["task"], r["shift"], r["method"]) == ("two", shift, "fowm")
        )
        == [0, 1, 2]
        for shift in ("grid", "wave")
    )
    if paired_fowm:
        modes.append("fowm")
    title = tr("Two-Room · Held-out score", "Two-Room · 留出起点得分")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 474" width="1120" height="474" role="img" aria-labelledby="title">',
        f'<title id="title">{title}</title>',
        '<rect width="1120" height="474" fill="#f8fbfc" rx="18"/>',
        '<g font-family="Arial, DejaVu Sans, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#162e41">',
    ]

    def text(x, y, val, size=18, anchor="start", weight=500, color="#173046"):
        lines.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" '
            f'font-size="{size}" fill="{color}">{escape(str(val))}</text>'
        )

    def path(coords, color, width, extra=""):
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        lines.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linejoin="round" {extra}/>'
        )

    text(34, 47, title, 26, weight=700)
    labels = ["JEPA-TTT", "PPO-TTT", tr("Frozen JEPA", "冻结 JEPA"), "FOWM"]
    positions = [462, 625, 921, 785] if paired_fowm else [574, 753, 927]
    for n, x in enumerate(positions):
        name = labels[n]
        path([(x, 40), (x + 34, 40)], COLORS[n], 4, 'stroke-dasharray="7 4"' if n == 2 else "")
        text(x + 43, 47, name, 18, weight=700, color=COLORS[n])
    for col, (shift, name) in enumerate(
        [
            ("grid", tr("Grid rotation", "网格旋转")),
            ("wave", tr("Spatial wave", "空间波动")),
        ]
    ):
        x0 = 79 + col * 542
        text(x0, 106, name, 24, weight=700)

        def px(i, x0=x0):
            return x0 + 45 * i

        def py(y):
            return 366 - 230 * y

        for tick in range(5):
            y = py(tick * 0.25)
            path([(px(0), y), (px(10), y)], "#d5e2e8", 1.5)
            text(x0 - 13, y + 6, f"{tick * 0.25:g}", 16, "end", color="#405b70")
        for i in range(0, 11, 2):
            text(px(i), 396, i * 50, 17, "middle", color="#405b70")
        traces = {}
        for index, mode in enumerate(modes):
            chosen = [
                r
                for r in runs
                if r["task"] == "two" and r["shift"] == shift and r["method"] == mode
            ]
            if mode == "frozen":
                assert len(chosen) == 1
                level = py(chosen[0]["scores"][0])
                path([(px(0), level), (px(10), level)], COLORS[2], 2.5, 'stroke-dasharray="8 6"')
                continue
            assert sorted(r["seed"] for r in chosen) == [0, 1, 2]
            assert all(r["times"] == list(range(0, 501, 50)) for r in chosen)
            stats = [(mean(z), stdev(z)) for z in zip(*(r["scores"] for r in chosen))]
            top = [(px(i), py(min(m + s, 1.0))) for i, (m, s) in enumerate(stats)]
            bottom = [(px(i), py(max(m - s, 0.0))) for i, (m, s) in enumerate(stats)]
            band = " ".join(f"{x:.2f},{y:.2f}" for x, y in top + bottom[::-1])
            lines.append(f'<polygon points="{band}" fill="{COLORS[index]}" fill-opacity=".13"/>')
            traces[index] = [(px(i), py(m)) for i, (m, _) in enumerate(stats)]
        for idx, series in traces.items():
            path(series, COLORS[idx], 4)
            for x, y in series:
                lines.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.1" fill="{COLORS[idx]}" stroke="white" stroke-width="1.4"/>'
                )
    text(
        560,
        446,
        tr(
            "Deployment episodes   ·   Mean ± 1 sample SD across 3 runs   ·   100 fixed starts",
            "横轴为部署轮次   ·   三次部署均值 ± 1 个样本标准差   ·   100 个固定起点",
        ),
        18,
        "middle",
        color="#405b70",
    )
    return "\n".join(lines + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "results/v2/tables")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/media")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for lang in ("en", "zh"):
        (args.output / f"v2-two-room-{lang}.svg").write_text(
            draw(args.tables, lang), encoding="utf-8"
        )
