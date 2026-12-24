"""Render actual Two-Room plan traces from the matched proposal experiment.

The camera geometry is taken from the same simulator used for evaluation.
Trajectory lines, target markers and numbers are added for the reader.
"""

import argparse
from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from swap_proposal import SLOT, JUDGES, pool_arrays, reset
from tasks import ROOT, Task

GAMMA = 0.99 ** np.arange(1, 6)
INK = "#142f41"
SUB = "#395769"
RED = "#b24917"
TEAL = "#007563"
VIOLET = "#7250bb"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def pairs(root, shift, seed):
    folder = root / "rank/two" / shift / f"run{seed}"
    a = read(folder / "ranking.json")
    b = read(root / "proposal-swap" / shift / f"run{seed}.json")
    assert a["complete"] and b["slot"] == SLOT and len(a["states"]) == len(b["states"]) == 32
    for state, change in zip(a["states"], b["states"]):
        assert state["seed"] == change["seed"] and state["context_sha"] == change["context_sha"]
        yield folder, state, change


def example(root):
    """Median ceiling increase for a disagreement in the two follow-up grid pools."""
    choices = []
    for seed in (1, 2):
        for _, state, change in pairs(root, "grid", seed):
            increase = np.dot(change["scores"], GAMMA) - max(state["actual"])
            selected = [int(np.argmax(change["predictions"][k]["after"])) for k in JUDGES]
            if increase > 1e-6 and selected[0] != SLOT and selected[1] == SLOT:
                choices.append((float(increase), state["seed"]))
    if not choices:
        raise ValueError("No qualifying example. Pass an explicit --start.")
    choices.sort()
    return choices[(len(choices) - 1) // 2][1], len(choices)


@lru_cache(maxsize=64)
def wall_rectangles(bits):
    """Lossless rectangle encoding of the native 224 x 224 collision mask."""
    pix = np.frombuffer(bits, dtype=np.uint8).reshape(224, 224)
    out = []
    start = 0
    for end in range(1, 225):
        if end < 224 and np.array_equal(pix[start], pix[end]):
            continue
        limits = np.flatnonzero(np.diff(np.pad(pix[start], 1)))
        for x1, x2 in limits.reshape(-1, 2):
            out.append([int(x1), start, int(x2 - x1), end - start])
        start = end
    copy = np.zeros_like(pix)
    for x, y, w, h in out:
        copy[y : y + h, x : x + w] = 1
    np.testing.assert_array_equal(copy, pix)
    return out


def replay(task, shift, run, folder, state, change):
    prefix, old, block_scores = pool_arrays(folder, state)
    traces = []
    target = None
    walls = None
    for i, commands in enumerate([*old, np.asarray(change["proposal"], np.float32)]):
        env, _ = reset(task, shift, state, prefix)
        try:
            if i == 0:
                target = env.env.target_position.numpy().tolist()
                walls = env.env._wall_and_door_masks()[0].cpu().numpy()
            path = [env.env.agent_position.numpy().tolist()]
            ended = False
            length = 0
            curve = []
            for step, a in enumerate(commands.reshape(25, 2), 1):
                if not ended:
                    value, ended = env.step(a)
                    length = step
                path.append(env.env.agent_position.numpy().tolist())
                if not step % 5:
                    curve.append(value)
            expected = block_scores[i] if i < 16 else change["scores"]
            np.testing.assert_allclose(curve, expected, atol=1e-8, rtol=0)
            if i == 16:
                assert length == change["steps"]
            traces.append(
                dict(
                    path=np.round(np.asarray(path), 3).tolist(),
                    steps=length,
                    hit=bool(ended),
                    rewards=[float(v) for v in curve],
                    total=float(np.dot(curve, GAMMA)),
                )
            )
        finally:
            env.close()
    assert len({tuple(r["path"][0]) for r in traces}) == 1
    row = dict(
        seed=state["seed"],
        shift=shift,
        run=run,
        slot=SLOT,
        target=target,
        traces=traces,
        choice={},
        walls=wall_rectangles(walls.astype(np.uint8).tobytes()),
    )
    for key in JUDGES:
        row["choice"][key] = decisions(change["predictions"][key])
    return row, walls


def decisions(measure):
    result = {}
    for label in ("before", "after"):
        order = np.argsort(-np.asarray(measure[label]), kind="stable")
        result[label] = int(order[0])
        result[label + "_rank"] = int(np.flatnonzero(order == SLOT)[0]) + 1
        result[label + "_scores"] = measure[label]
    return result


def add_peers(root, rows):
    models = {}
    for shift in ["grid", "wave"]:
        for seed in range(3):
            records = read(root / f"cross-selectors/{shift}/run{seed}.json")
            for sample in records["states"]:
                models[shift, seed, sample["seed"]] = sample["predictions"]
    assert len(models) == len(rows) == 192
    for row in rows:
        source = row["shift"] + "-run" + str(row["run"])
        scores = models[row["shift"], row["run"], row["seed"]]
        for key, p in scores.items():
            value = decisions(p)
            if key == "frozen" or key == source:
                reference = row["choice"]["frozen" if key == "frozen" else "dense-replay"]
                assert (value["before"], value["after"]) == (
                    reference["before"],
                    reference["after"],
                )
            else:
                row["choice"][key] = value
        assert len(row["choice"]) == 7


@lru_cache(maxsize=40)
def font(size, bold):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 2 * size)


def dashed_path(points, step=7, mark=4):
    """Dash segments at uniform pixel distances along a polyline."""
    phase = 0.0
    for a, b in zip(points, points[1:]):
        length = math.dist(a, b)
        if length < 1e-6:
            continue
        offset = -phase
        while offset < length:
            start, stop = max(0, offset), min(length, offset + mark)
            if stop > start:
                yield [tuple(x + (y - x) * u / length for x, y in zip(a, b)) for u in (start, stop)]
            offset += step
        phase = (phase + length) % step


def frame(row, mask, t):
    w, h = 1088, 777
    img = Image.new("RGB", (w * 2, h * 2), "#f3f7f8")
    d = ImageDraw.Draw(img)

    def text(x, y, a, size=18, color=INK, bold=False, align="lm"):
        d.text((2 * x, 2 * y), a, font=font(size, bold), fill=color, anchor=align)

    def rect(left, top, right, bottom, c, r=0):
        d.rounded_rectangle((left * 2, top * 2, right * 2, bottom * 2), 2 * r, fill=c)

    def point(xy, r, fill, stroke, width):
        x, y = xy
        d.ellipse(
            (x - 2 * r, y - 2 * r, x + 2 * r, y + 2 * r), fill=fill, outline=stroke, width=width * 2
        )

    hint = "GRID ROTATION" if row["shift"] == "grid" else "SPATIAL WAVE"
    text(27, 28, "TWO-ROOM   /   " + hint, 16, TEAL, True)
    text(27, 68, "Who picks the new plan?", 34, INK, True)
    text(w - 29, 29, "Same 16 options for both selectors", 17, SUB, False, "rm")
    text(w - 29, 69, f"Step   {t:02} / 25", 22, INK, True, "rm")
    rect(28, 99, w - 28, 104, "#d3e0e3", 2)
    if t:
        rect(28, 99, 28 + (w - 56) * t / 25, 104, TEAL, 2)
    traces = row["traces"]
    for j, (key, title, ink) in enumerate(
        zip(JUDGES, ["Frozen JEPA", "JEPA-TTT  ·  500 episodes"], [RED, TEAL])
    ):
        x = 20 + 529 * j
        rect(x, 120, x + 519, 700, "#ffffff", 14)
        text(x + 23, 153, title, 21, ink, True)
        slot = row["choice"][key]["after"]
        text(x + 495, 153, f"Plan {slot + 1:02}", 19, INK, True, "rm")
        selected = traces[16 if slot == SLOT else slot]
        u, v, size = x + 50, 183, 418

        def px(pos):
            return (
                round(2 * (u + (pos[0] + 0.5) * size / 224)),
                round(2 * (v + (pos[1] + 0.5) * size / 224)),
            )

        # The binary wall mask is taken directly from the native environment.
        bitmap = np.where(
            mask[:, :, None], np.asarray([31, 56, 72]), np.asarray([244, 247, 248])
        ).astype(np.uint8)
        tile = Image.fromarray(bitmap).resize((size * 2, size * 2), Image.Resampling.NEAREST)
        img.paste(tile, (2 * u, 2 * v))
        for i, r in enumerate(traces[:16]):
            if i != SLOT:
                d.line([px(p) for p in r["path"]], fill="#c3d1d9", width=3, joint="curve")
        goal = px(row["target"])
        point(goal, 16 * size / 224, "#fff1bc", "#a3750c", 2)
        point(goal, 4, "#a3750c", None, 0)
        traj = [px(p) for p in traces[16]["path"]]
        for part in dashed_path(traj, step=21, mark=13):
            d.line(part, fill=VIOLET, width=6)
        point(traj[-1], 5, "#ffffff", VIOLET, 2)
        shown = [px(p) for p in selected["path"][: t + 1]]
        if len(shown) > 1:
            d.line(shown, fill="#ffffff", width=13, joint="curve")
            d.line(shown, fill=ink, width=8, joint="curve")
        point(shown[0], 5, "#ffffff", INK, 2)
        point(shown[-1], 9, ink, "#ffffff", 2)
        acc = float(np.dot(selected["rewards"][: t // 5], GAMMA[: t // 5]))
        rank = row["choice"][key]["after_rank"]
        text(x + 24, 630, f"Rank of plan {SLOT + 1:02}", 18, SUB)
        text(x + 495, 630, f"{rank} / 16", 20, VIOLET, True, "rm")
        text(x + 24, 669, "Realized return of selected plan", 18, SUB)
        text(x + 495, 669, f"{acc:.3f}" if t >= 5 else "—", 24, ink, True, "rm")
    d.line((54, 1453, 116, 1453), fill="#aec4ce", width=5)
    text(69, 726, "15 unchanged plans", 17, SUB, True)
    for k in range(3):
        d.line((592 + 23 * k, 1453, 607 + 23 * k, 1453), fill=VIOLET, width=5)
    text(339, 726, f"Plan {SLOT + 1:02}  ·  new proposal", 17, VIOLET, True)
    point((1230, 1452), 8, "#fff1bc", "#a3750c", 2)
    text(633, 726, "Goal", 17, SUB, True)
    text(w - 28, 726, "Start " + str(row["seed"]), 17, SUB, False, "rm")
    text(
        28,
        758,
        "The selectors see the same images. Trajectories and goal markers are drawn for this replay.",
        16,
        SUB,
    )
    return img.resize((w, h), Image.Resampling.LANCZOS)


def main(args):
    torch.set_num_threads(1)
    if args.html and not args.dump:
        raise ValueError("Building the standalone explorer requires --dump for all 192 states.")
    task = Task("two")
    if args.start is None:
        if args.shift != "grid":
            raise ValueError("Supply --start for the spatial wave.")
        args.start, n = example(args.inputs)
        print("Median example", args.start, "from", n, "qualifying starts")
    groups = []
    selected = None
    for shift in ["grid", "wave"] if args.dump else [args.shift]:
        for r in range(3):
            if not args.dump and selected is not None:
                break
            for folder, before, after in pairs(args.inputs, shift, r):
                keep = before["seed"] == args.start and args.shift == shift
                if not (args.dump or keep):
                    continue
                row, walls = replay(task, shift, r, folder, before, after)
                groups.append(row)
                if keep:
                    selected = (row, walls)
            if args.dump:
                print(shift, r, len(groups), flush=True)
    if selected is None:
        raise ValueError("Unknown start")
    if args.dump:
        assert len(groups) == 192
        add_peers(args.inputs, groups)
        args.dump.parent.mkdir(parents=True, exist_ok=True)
        args.dump.write_text(json.dumps(groups, separators=(",", ":"), allow_nan=False) + "\n")
    row, walls = selected
    if args.html:
        payload = json.dumps(
            {"start": row["seed"], "shift": row["shift"], "records": groups},
            separators=(",", ":"),
            allow_nan=False,
        )
        assert "<" not in payload
        template = Path(__file__).with_name("swap_explorer.html").read_text(encoding="utf8")
        assert template.count("__EXPERIMENT_DATA__") == 1
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(template.replace("__EXPERIMENT_DATA__", payload), encoding="utf8")
    images = [frame(row, walls, t) for t in range(26)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        args.out,
        save_all=True,
        append_images=images[1:],
        loop=0,
        duration=[900] + [170] * 24 + [2500],
        quality=92,
        method=6,
    )
    if args.poster:
        images[-1].save(args.poster)
    with Image.open(args.out) as check:
        assert check.n_frames == 26 and check.size == images[0].size
        for step in range(26):
            check.seek(step)
            check.load()
    print(
        "Verified",
        len(groups) * 17,
        "native plan replays. WebP start",
        row["seed"],
        [row["choice"][k]["after"] + 1 for k in JUDGES],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    p.add_argument("--shift", choices=["grid", "wave"], default="grid")
    p.add_argument("--start", type=int)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--poster", type=Path)
    p.add_argument(
        "--html", type=Path, help="Write a self-contained interactive viewer for all starts."
    )
    p.add_argument("--dump", type=Path, help="Replay all 192 states and save the trajectories.")
    main(p.parse_args())
