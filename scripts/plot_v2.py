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


def overview(tables, language):
    """Show the same vertical scale across shifts, with the normalized AUC alongside."""
    from benchmark_index import SHIFTS, read

    def tr(en, zh):
        return zh if language == "zh" else en

    labels = [
        ("dense-replay", "JEPA-TTT", COLORS[0]),
        ("fowm", "FOWM", COLORS[3]),
        ("ppo-ttt", "PPO-TTT", COLORS[1]),
        ("frozen", tr("Frozen", "冻结"), COLORS[2]),
        ("ada-trainable", "AdaJEPA", "#3c5363"),
    ]
    cells = {}
    for suite in ["archive", "formal-ppo", "formal-fowm", "formal"]:
        p = tables / (suite + "-runs.json")
        if not p.is_file():
            continue
        runs = json.loads(p.read_text())
        for r in read(tables / (suite + ".csv")):
            k = (r["task"], r["shift"], r["method"])
            if k[-1] not in [v[0] for v in labels] or (k[-1] != "frozen" and r["n"] != "3"):
                continue
            entries = [v for v in runs if (v["task"], v["shift"], v["method"]) == k]
            assert len(entries) == int(r["n"]) and k not in cells
            scores = [mean(q) for q in zip(*(v["scores"] for v in entries))]
            if k[-1] in ("frozen", "ada-trainable"):
                assert len(scores) == 1
                auc = scores[0]
            else:
                assert all(v["times"] == list(range(0, 501, 50)) for v in entries)
                auc = sum((a + b) * 0.05 for a, b in zip(scores, scores[1:]))
            assert abs(auc - float(r["auc"])) < 1e-8
            cells[k] = (scores, auc)
    w, h = 1180, 1116
    title = tr("Held-out scores across eight shifts", "八种扰动下的留出得分")
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="title">',
        f'<title id="title">{title}</title>',
        f'<rect width="{w}" height="{h}" fill="#f2f6f7" rx="16"/>',
        '<g font-family="Arial, DejaVu Sans, Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
    ]

    def text(x, y, t, size=17, color="#183243", weight=500, align="start"):
        s.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{escape(t)}</text>'
        )

    def line(x1, y1, x2, y2, width=1, ink="#d7e2e5", style=""):
        s.append(
            f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{ink}" stroke-width="{width}" {style}/>'
        )

    text(28, 42, title, 29, weight=700)
    text(
        w - 28,
        41,
        tr(
            "0 – 500 episodes   /   100 evaluation starts",
            "部署 0 至 500 轮   /   每次评测 100 个起点",
        ),
        18,
        "#335066",
        600,
        "end",
    )
    for j, (t, h0, en, zh) in enumerate(SHIFTS):
        x = 18 + 580 * (j % 2)
        y = 66 + (j // 2) * 246
        s.append(f'<rect x="{x}" y="{y}" width="564" height="231" rx="13" fill="#ffffff"/>')
        text(x + 18, y + 34, tr(en, zh), 21, weight=700)
        text(x + 544, y + 33, "AUC", 16, "#456074", 700, "end")
        l, r = x + 51, x + 348
        top, end = y + 60, y + 190
        for score in [0, 0.5, 1]:
            yy = end - (end - top) * score
            text(l - 10, yy + 6, f"{score:.1f}", 16, "#425b70", 500, "end")
            line(l, yy, r, yy)
        for step in [0, 250, 500]:
            xx = l + (r - l) * step / 500
            text(xx, y + 216, str(step), 16, "#425b70", 500, "middle")
        assert (t, h0, "frozen") in cells and (t, h0, "dense-replay") in cells
        for i in (3, 2, 1, 0, 4):
            key, name, ink = labels[i]
            row = cells.get((t, h0, key))
            yy = y + 66 + 33 * i
            text(x + 378, yy, name, 16, ink if row else "#586c79", 650)
            text(
                x + 544,
                yy,
                f"{row[1]:.3f}" if row else "—",
                17,
                ink if row else "#586c79",
                700,
                "end",
            )
            if row is None or i == 4:
                continue
            values = row[0]
            if i == 3:
                yy = end - values[0] * (end - top)
                line(l, yy, r, yy, 2.2, ink, 'stroke-dasharray="6 5"')
                continue
            coords = [(l + (r - l) * k / 10, end - v * (end - top)) for k, v in enumerate(values)]
            pts = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
            width = 3.6 if i == 0 else 2.8
            s.append(
                f'<polyline points="{pts}" fill="none" stroke="{ink}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>'
            )
            a, b = coords[-1]
            s.append(
                f'<circle cx="{a}" cy="{b}" r="4.0" fill="{ink}" stroke="white" stroke-width="1"/>'
            )
    text(
        29,
        1068,
        tr(
            "Solid lines show three-run means. Dashes mark the frozen score. The right columns give normalized AUC.",
            "实线为三次部署的平均分，虚线为冻结得分。各面板右侧列出归一化 AUC。",
        ),
        17,
        "#314e63",
        600,
    )
    note = tr(
        "AdaJEPA restarts each trial. Its mean appears only in the AUC column.",
        "逐轮 AdaJEPA 每次试验都重置参数，只在右侧列出平均分。",
    )
    if len(cells) < 40:
        note += tr(
            " A dash in the table means a three-run group is pending.",
            "表中横线表示该组尚未收齐三次运行。",
        )
    text(29, 1095, note, 17, "#314e63", 500)
    return "\n".join(s + ["</g>", "</svg>", ""])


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
        (args.output / f"v2-overview-{lang}.svg").write_text(
            overview(args.tables, lang), encoding="utf-8"
        )
