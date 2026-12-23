"""Replay one representative Cube state with the exact commands from search_rollout.py.

Rendering uses the recorded experiment's MuJoCo camera. Overlays and score
curves are drawn in a separate panel and never enter the controller.
"""

from argparse import ArgumentParser
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tasks import ROOT, Task

METHODS = ("frozen", "repeat-500")
BUDGETS = ("small", "large")
W, H = 1104, 696
PAPER = "#f4f6f4"
INK = "#122d38"
MUTED = "#36565f"
GOLD = "#b15313"
TEAL = "#007661"
LINE = "#d3deda"


def select(root):
    runs = [json.loads((root / key / "run0.json").read_text())["rows"][8:] for key in METHODS]
    assert all([v["seed"] for v in rows] == list(range(1000008, 1000100)) for rows in runs)
    x = np.array(
        [
            [
                [
                    [r["budgets"][b][y + "_return"] for y in ("prediction", "realized")]
                    for b in BUDGETS
                ]
                for r in rows
            ]
            for rows in runs
        ]
    ).transpose(1, 0, 2, 3)

    # Absolute distance to the center, standardized separately for all eight
    # returns and all four within-method changes. No success filter.
    def distance(a):
        return (abs(a - a.mean(0)) / a.std(0)).reshape(len(a), -1).sum(1)

    index = int(np.argmin(distance(x) + distance(x[:, :, 1, :] - x[:, :, 0, :])))
    return [rows[index] for rows in runs]


def replay(task, record, budget):
    env = task.env(record["seed"], "quadratic")
    result = record["budgets"][budget]
    try:
        frames = [env.render().copy()]
        assert hashlib.sha256(frames[0].tobytes()).hexdigest() == record["frame"]
        hit = False
        count = 0
        for i, a in enumerate(np.asarray(result["actions"], dtype=np.float32).reshape(25, 3), 1):
            if not hit:
                score, hit = env.step(a)
                count += 1
                frames.append(env.render().copy())
            else:
                frames.append(frames[-1])
            if i % 5 == 0:
                np.testing.assert_allclose(score, result["realized"][i // 5 - 1], rtol=0, atol=1e-8)
        assert count == result["executed_steps"]
        return [Image.fromarray(z) for z in frames]
    finally:
        env.close()


@lru_cache(maxsize=48)
def font(size, bold):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size=size)


def draw(groups, frames, t):
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)

    def text(x, y, value, size=18, color=INK, bold=False, anchor="lm"):
        d.text((x, y), str(value), fill=color, font=font(size, bold), anchor=anchor)

    text(26, 30, "CUBE    /    QUADRATIC COUPLING", 16, TEAL, True)
    text(26, 72, "Does more search find a better plan?", 34, INK, True)
    text(W - 26, 33, "Same start  ·  One open-loop plan", 17, MUTED, False, "rm")
    text(W - 26, 72, f"Step  {t:02} / 25", 23, INK, True, "rm")
    d.rounded_rectangle((26, 100, W - 26, 105), 3, fill=LINE)
    if t:
        d.rounded_rectangle((26, 100, 26 + int((W - 52) * t / 25), 105), 3, fill=TEAL)
    for c, label in enumerate(
        ("32 candidates  ×  3 iterations", "256 candidates  ×  6 iterations")
    ):
        text(280 + 544 * c, 132, label, 21, INK, True, "mm")
    for row, group in enumerate(groups):
        for c, budget in enumerate(BUDGETS):
            source = group["budgets"][budget]
            x, y = 18 + c * 542, 155 + row * 250
            d.rounded_rectangle((x, y, x + 526, y + 241), 15, fill="#ffffff", outline=LINE, width=1)
            im.paste(frames[row, c][t], (x + 9, y + 9))
            a = x + 248
            text(a, y + 28, ("Frozen JEPA", "JEPA-TTT  ·  500")[row], 22, INK, True)
            text(a, y + 59, "Predicted", 17, GOLD, True)
            text(x + 506, y + 59, f"{source['prediction_return']:.2f}", 21, GOLD, True, "rm")
            text(a, y + 88, "Realized", 17, TEAL, True)
            total = sum(v * 0.99 ** (i + 1) for i, v in enumerate(source["realized"][: t // 5]))
            text(x + 506, y + 88, f"{total:.2f}" if t >= 5 else "—", 21, TEAL, True, "rm")
            left, right, top, bottom = a, x + 506, y + 116, y + 201
            for j in range(4):
                v = bottom - j * (bottom - top) / 3
                d.line((left, v, right, v), fill="#dde6e3", width=1)
            for j in range(6):
                u = left + (right - left) * j / 5
                text(u, bottom + 17, 5 * j, 14, MUTED, False, "mm")
            for key, stop, col in (("prediction", 5, GOLD), ("realized", t // 5, TEAL)):
                vals = np.r_[
                    0,
                    np.cumsum(
                        np.array(source[key][:stop]) * np.power(0.99, np.arange(1, stop + 1))
                    ),
                ]
                pts = [
                    (left + (right - left) * i / 5, bottom - v * (bottom - top) / 3.6)
                    for i, v in enumerate(vals)
                ]
                if stop:
                    d.line(pts, fill=col, width=4, joint="curve")
                for u, v in pts[1:]:
                    d.ellipse((u - 4, v - 4, u + 4, v + 4), fill=col)
    text(
        26,
        671,
        "Cumulative discounted return   ·   scored every 5 steps   ·   higher is better",
        17,
        MUTED,
    )
    text(W - 26, 671, f"Seed {groups[0]['seed']}", 16, MUTED, False, "rm")
    return im


def main(args):
    rows = select(args.inputs)
    assert rows[0]["frame"] == rows[1]["frame"]
    task = Task("cube")
    frames = {(i, j): replay(task, g, b) for i, g in enumerate(rows) for j, b in enumerate(BUDGETS)}
    panels = [draw(rows, frames, t) for t in range(26)]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    panels[0].save(
        args.out,
        save_all=True,
        append_images=panels[1:],
        loop=0,
        duration=[800] + [160] * 24 + [2600],
        quality=88,
        method=6,
    )
    with Image.open(args.out) as clip:
        assert clip.n_frames == 26 and clip.size == (W, H)
        for i in range(26):
            clip.seek(i)
            clip.load()
    if args.poster:
        panels[-1].save(args.poster)
    print("Replayed four plans from", rows[0]["seed"], "and checked 20 scores.")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records/search-open")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--poster", type=Path)
    main(p.parse_args())
