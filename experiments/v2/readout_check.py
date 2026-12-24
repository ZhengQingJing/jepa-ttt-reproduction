"""Hold real images and the task head fixed while changing the visual model.

This test uses the observed action prefix only. The planner does not generate
new proposals, and neither predicted future latents nor task labels enter
the model. The simulator scores are used for the post-hoc comparison.
"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tasks import ROOT, Task, SHIFTS, write_json
from common import amp
from rank import process, Policy
from adapt import names_digest


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def collect(task, source, h):
    frames = []
    records = []
    for run in range(3):
        pool = read(source / f"rank/{task.key}/{h}/run{run}/ranking.json")
        cfg = pool["config"]
        assert pool["complete"] and len(pool["states"]) == 32
        assert (cfg["task"], cfg["shift"], cfg["seed"]) == (task.key, h, run)
        for state in pool["states"]:
            prefix = np.asarray(state["prefix"], np.float32)
            assert prefix.shape == (2, 5, task.dim)
            env = task.env(state["seed"], h)
            try:
                initial = env.render().copy(order="K")
                observed, values, hit, steps = process(env, prefix, False)
            finally:
                env.close()
            assert not hit and steps == 10
            key = hashlib.sha256(np.stack([initial] + observed).tobytes()).hexdigest()
            assert key == state["context_sha"]
            records.append(dict(seed=state["seed"], context_sha=key, actual=values))
            frames.extend(observed)
    assert len({r["seed"] for r in records}) == 96 and len(frames) == 192
    return frames, records


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    task = Task(args.task)
    h = args.shift
    assert h in SHIFTS[args.task]
    frames, records = collect(task, args.inputs, h)
    learned = {}
    base = None
    for i in args.seeds:
        args.seed = i
        controller = Policy(task, args.models / task.key / h, args, methods=("frozen", "full"))
        history = controller.manifest["full"]
        assert history["complete"] and history["episode"] == 500 and history["updates"] == 250
        assert history["initial"] == controller.base
        assert history["final"]["reward"] == controller.base["reward"]
        assert history["final"]["encoder"] != controller.base["encoder"]
        if base is None:
            base = controller.base
        else:
            assert base == controller.base
        for method in ["frozen", "full"]:
            controller.switch(method)
            expected = controller.base if method == "frozen" else history["final"]
            assert names_digest(controller.p) == expected
            values = []
            for j in range(0, len(frames), 32):
                with amp():
                    coords = controller.latent(frames[j : j + 32])
                    values.extend(controller.p.head(coords).flatten().float().cpu().tolist())
            assert names_digest(controller.p) == expected
            estimates = np.asarray(values).reshape(-1, 2)
            key = "frozen" if method == "frozen" else f"full-{i}"
            for rec, z in zip(records, estimates):
                if key in rec:
                    np.testing.assert_array_equal(rec[key], z)
                rec[key] = z.tolist()
        learned[str(i)] = history["final"]
        del controller
    result = dict(
        task=task.key,
        shift=h,
        starts=96,
        steps=[5, 10],
        initial=base,
        adapted=learned,
        states=records,
    )
    write_json(args.out / "readout" / task.key / f"{h}.json", result)
    oracle = np.array([r["actual"] for r in records])
    print(
        task.key,
        h,
        "observations",
        oracle.size,
        "MSE",
        {
            k: float(np.square(np.array([r[k] for r in records]) - oracle).mean())
            for k in ["frozen"] + [f"full-{i}" for i in args.seeds]
        },
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("two", "reacher", "cube"))
    p.add_argument("shift")
    p.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "runs/v2")
    p.add_argument("--seeds", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    p.set_defaults(samples=256, elites=32, iterations=6, eager=True)
    run(p.parse_args())
