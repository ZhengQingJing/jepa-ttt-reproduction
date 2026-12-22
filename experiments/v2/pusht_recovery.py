"""Sufficient no-return condition for the unbounded PushT rotation.

The disk is kinematic. Its PD velocity is updated before every position
integration. An arbitrary future controller may see the full simulator
state. The only restriction in this calculation is the task's command box.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from tasks import Task, write_json
from pusht_dynamics import replay, response


def bounds(direct, rotated, width, radius, horizon):
    # In coordinates centered at the arena center, p and v are complex planar
    # coordinates. For a fixed target over one outer step: s' = A s + b u.
    b = 1j * np.array([1 - direct[0, 0], -direct[1, 0]])
    powers = [np.eye(2, dtype=np.complex128)]
    for _ in range(horizon):
        powers.append(powers[-1] @ rotated)
    rows = np.array([power[0, :] for power in powers])
    u_max = (width / 2) * np.sqrt(2.0)
    # A disk intersecting the arena must have center norm <= half the
    # arena diagonal plus the radius. The command box is enclosed by a disk.
    vis_max = u_max + radius
    control = np.r_[0.0, np.cumsum(np.abs(rows[:-1] @ b) * u_max)]
    return rows, control, vis_max, b


def inspect(states, commands, system, rotation, width):
    rows, control, vis_max, b = system
    center = width / 2 * (1 + 1j)
    z = np.stack(
        [states[:, 0] + 1j * states[:, 1] - center, states[:, 5] + 1j * states[:, 6]], axis=1
    )
    assert np.max(np.abs(commands)) <= 1.000001
    u = (commands[:, 0].astype(np.float64) + 1j * commands[:, 1].astype(np.float64)) * width / 2
    expected = z[:-1] @ rotation.T + u[:, None] * b
    err = np.linalg.norm(z[1:] - expected, axis=1) / np.maximum(1.0, np.linalg.norm(z[1:], axis=1))
    # Physical targets from the original float32 command conversion are
    # rounded to arena coordinates. Check the same conversion exactly.
    target = (commands + 1.0) * (width / 2)
    ur = target[:, 0].astype(float) + 1j * target[:, 1].astype(float) - center
    expected = z[:-1] @ rotation.T + ur[:, None] * b
    exact = np.linalg.norm(z[1:] - expected, axis=1) / np.maximum(
        1.0, np.linalg.norm(z[1:], axis=1)
    )
    assert exact.max() < 1e-9, float(exact.max())
    first = None
    min_margin = None
    for t in range(len(commands)):
        n = len(z) - t
        # Reverse triangle inequality for every future step, including now.
        # The factor below is conservative near the float64 boundary.
        free = np.abs(rows[:n] @ z[t])
        margin = free - control[:n] - vis_max
        safety = 1e-8 * (free + control[:n] + vis_max)
        if np.all(margin > safety):
            first = t
            min_margin = float(margin.min())
            assert np.all(np.abs(z[t:, 0]) > vis_max)
            break
    return dict(
        first_excluded=first,
        minimum_margin_px=min_margin,
        max_relative_error=float(exact.max()),
        raw_float_conversion_error=float(err.max()),
    )


def main(args):
    task = Task("pusht")
    env = task.env(2000000, "action")
    direct, A, params = response(env)
    width = env.base.window_size
    radius = next(iter(env.base.agent.shapes)).radius
    assert env.base.agent.body_type == env.base.agent.KINEMATIC
    env.close()
    systems = {}
    groups = {}
    cmd = torch.load(args.archive, map_location="cpu", weights_only=True)["a"].numpy()
    streams = {
        "diagnostic": {2000000 + i: a for i, a in enumerate(cmd)},
        "frozen_cem": {
            int(k): np.asarray(row["trace"]["commands"], np.float32)
            for k, row in json.loads(args.cem.read_text()).items()
        },
    }
    for name, inputs in streams.items():
        results = {}
        for seed, actions in inputs.items():
            row, _, actual, states = replay(task, seed, "action", actions)
            np.testing.assert_array_equal(actual, actions)
            n = len(actions)
            if n not in systems:
                systems[n] = bounds(direct, A, width, radius, n)
            result = inspect(states, actions, systems[n], A, width)
            assert (
                result["first_excluded"] is None or result["first_excluded"] > row["last_visible"]
            )
            result.update(last_visible=row["last_visible"], horizon=n)
            results[str(seed)] = result
        ts = [x["first_excluded"] for x in results.values() if x["first_excluded"] is not None]
        stats = dict(
            episodes=len(results),
            excluded=len(ts),
            by_50=sum(t <= 50 for t in ts),
            median=float(np.median(ts)) if ts else None,
            earliest=min(ts) if ts else None,
            latest=max(ts) if ts else None,
            max_error=max(x["max_relative_error"] for x in results.values()),
        )
        print(name, stats, flush=True)
        groups[name] = dict(summary=stats, episodes=results)
    write_json(
        args.out,
        dict(
            width=width,
            radius=radius,
            params=params,
            method="reverse_triangle_inequality_over_remaining_horizon",
            groups=groups,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--cem", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args())
