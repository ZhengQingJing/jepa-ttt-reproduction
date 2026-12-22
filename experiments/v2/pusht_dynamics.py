"""Paired PushT diagnostics for the 90-degree action rotation.

The primary action branch is the public task, without alterations. The
bounded branch clips the transformed target before PD control and is a
separate sensitivity test. No branch trains an agent or uses evaluation
transitions for learning.
"""

from pathlib import Path
import argparse
import numpy as np
from tasks import Task, write_json


def response(env):
    # Pymunk's kinematic pusher integrates the velocity set by the PD
    # controller. One external command is held over several physics substeps.
    b = env.base
    dt = float(b.dt)
    alpha = 1 - b.k_v * dt
    sub = np.array([[1 - b.k_p * dt * dt, dt * alpha], [-b.k_p * dt, alpha]])
    n = int(1 / (dt * b.control_hz))
    direct = np.linalg.matrix_power(sub, n)
    # In complex coordinates multiplying by i rotates by +90 degrees.
    # The rotated target is held fixed during each outer control step.
    rotated = np.array(
        [[(1 - 1j) + 1j * direct[0, 0], direct[0, 1]], [1j * direct[1, 0], direct[1, 1]]]
    )
    return (
        direct,
        rotated,
        dict(
            kp=b.k_p,
            kv=b.k_v,
            dt=dt,
            substeps=n,
            ordinary_radius=float(abs(np.linalg.eigvals(direct)).max()),
            rotated_radius=float(abs(np.linalg.eigvals(rotated)).max()),
        ),
    )


def replay(task, seed, kind, commands=None):
    env = task.env(seed, "original" if kind == "original" else "action")
    if kind == "bounded":
        raw = env.target
        env.target = lambda a: np.clip(raw(a), 0.0, float(env.base.window_size))
    try:
        direct, rot, params = response(env)
        sampler = task.adapter.make_behavior(seed)
        states = [env.state()]
        scores = []
        actions = []
        residuals = []
        width = int(env.base.window_size)
        for i in range(300 if commands is None else len(commands)):
            cmd = sampler(env, i) if commands is None else commands[i]
            cmd = cmd.copy()
            x = states[-1]
            target = np.asarray(env.target(cmd))
            ex = direct @ np.stack((x[:2] - target, x[5:7]))
            ex[0] += target
            score, _ = env.step(cmd)
            y = env.state()
            fit = np.stack((y[:2], y[5:7]))
            residuals.append(np.linalg.norm(fit - ex) / max(1.0, np.linalg.norm(fit)))
            states.append(y)
            actions.append(cmd)
            scores.append(score)
        s = np.array(states)
        xy = s[1:, :2]
        outside = np.any((xy < 0) | (xy >= width), axis=1)
        moves = np.linalg.norm(np.diff(s[:, 2:4], axis=0), axis=-1) > 1e-5
        dist = np.linalg.norm(xy - width / 2, axis=1)
        radius = next(iter(env.base.agent.shapes)).radius
        invisible = np.any((xy < -radius) | (xy > width + radius), axis=1)
        row = dict(
            seed=seed,
            peak=max(scores),
            end=scores[-1],
            offscreen_fraction=float(invisible.mean()),
            center_outside_fraction=float(outside.mean()),
            first_invisible=int(np.where(invisible)[0][0]) + 1 if invisible.any() else None,
            last_visible=int(np.where(~invisible)[0][-1]) + 1 if not invisible.all() else 0,
            late_offscreen=float(invisible[50:].mean()),
            moves=int(moves.sum()),
            late_moves=int(moves[50:].sum()),
            max_center_distance=float(dist.max()),
            max_relative_residual=max(residuals),
        )
        return row, params, np.array(actions), s
    finally:
        env.close()


def main(args):
    task = Task("pusht")
    rows = {k: [] for k in ("original", "action", "bounded")}
    for i in range(args.count):
        seed = 2000000 + i
        original, params, cmd, s = replay(task, seed, "original")
        rows["original"].append(original)
        for kind in ("action", "bounded"):
            row, _, copied, ss = replay(task, seed, kind, cmd)
            np.testing.assert_array_equal(cmd, copied)
            np.testing.assert_allclose(ss[0], s[0], rtol=0, atol=1e-8)
            rows[kind].append(row)
        if i % 10 == 0:
            print(i, seed, rows["action"][-1], flush=True)
    summary = {}
    for group, entries in rows.items():
        summary[group] = dict(
            episodes=len(entries),
            ever_invisible=sum(r["first_invisible"] is not None for r in entries),
            never_seen_after_50=sum(r["last_visible"] <= 50 for r in entries),
            mean_peak=float(np.mean([r["peak"] for r in entries])),
            mean_late_offscreen=float(np.mean([r["late_offscreen"] for r in entries])),
            mean_late_moves=float(np.mean([r["late_moves"] for r in entries])),
            max_relative_residual=max(r["max_relative_residual"] for r in entries),
            median_last_visible=float(np.median([r["last_visible"] for r in entries])),
        )
    print(params, summary, flush=True)
    write_json(
        args.output,
        dict(
            command_source="original behavior replayed open loop",
            response=params,
            summary=summary,
            episodes=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
