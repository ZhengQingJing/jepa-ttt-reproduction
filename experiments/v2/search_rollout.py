"""Probe the predictions behind first-step CEM choices on Cube.

Both searches start with the same RGB observation, weights and random seed.
Execute their complete 25-step mean plans separately, without replanning,
to compare like-for-like predicted and realized discounted task scores.
This is a separate diagnostic from the closed-loop result in search_budget.py.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from adapt import CORE, names_digest
from cem import CEM
from common import amp
from experiment import digest
from rank import Policy, process
from run_jepa import generator
from tasks import Task, write_json

SHIFT = "quadratic"
METHODS = ("frozen", "dense-replay", "action-only", "correction")


def frame_hash(im):
    return hashlib.sha256(im.tobytes()).hexdigest()


@torch.no_grad()
def evaluate_group(task, policy, key, ids, solvers):
    p = policy.p
    frames = []
    for seed in ids:
        env = task.env(seed, SHIFT)
        try:
            frames.append(env.render().copy(order="K"))
        finally:
            env.close()
    rows = [dict(seed=i, frame=frame_hash(x), budgets={}) for i, x in zip(ids, frames)]
    z = policy.latent(frames).unsqueeze(1)
    past = z.new_empty(len(ids), 0, p.block_dim)
    fn = policy._adapter.rollout if key == "correction" else p.rollout
    for name, solver in solvers.items():
        actions = solver.plan(z, past, [generator(i) for i in ids], return_all=True)
        with amp():
            pred = fn(z, past, actions)
            forecast = p.head(pred).squeeze(-1).float().cpu().numpy()
        real_images = []
        truth = []
        lengths = []
        for seed, plan, row in zip(ids, actions.cpu().numpy(), rows):
            env = task.env(seed, SHIFT)
            try:
                assert frame_hash(env.render()) == row["frame"]
                images, scores, _, steps = process(env, plan, True)
                truth.append(scores)
                lengths.append(steps)
                real_images.extend(images)
            finally:
                env.close()
        obs = policy.latent(real_images).view(len(ids), 5, 192)
        with amp():
            actual_head = p.head(obs).squeeze(-1).float().cpu().numpy()
        latent_error = (pred.float() - obs).square().mean(-1).cpu().numpy()
        for idx, row in enumerate(rows):
            values = dict(
                prediction=forecast[idx].tolist(),
                realized=truth[idx],
                observed_head=actual_head[idx].tolist(),
                mse=latent_error[idx].tolist(),
            )
            for k in ("prediction", "realized", "observed_head"):
                values[k + "_return"] = float(np.dot(values[k], 0.99 ** np.arange(1, 6)))
            values["executed_steps"] = lengths[idx]
            values["actions"] = actions[idx].cpu().tolist()
            row["budgets"][name] = values
    return rows


def load_repeat(policy, args):
    """Load the independent episode-500 Cube repeat with its own provenance."""
    meta = json.loads(args.replay.read_text())
    assert (
        meta["shift"] == SHIFT
        and meta["deployment_seed"] == 0
        and meta["checkpoint_episode"] == 500
    )
    policy.switch("frozen")
    weights = torch.load(args.reference, map_location="cpu", weights_only=True)
    assert set(weights) == {k for k in policy.init if k.split(".")[0] in CORE}
    policy.p.model.load_state_dict({**policy.init, **weights})
    assert digest(policy.p.model, CORE) == meta["checkpoints"]["predictor_sha"]


def run(args, seed):
    opts = SimpleNamespace(seed=seed, samples=32, elites=4, iterations=3, eager=False)
    task = Task("cube")
    policy = Policy(task, args.models / "cube" / SHIFT, opts, methods=METHODS)
    extended = CEM(policy.p, 256, 32, 6)
    extended_corrected = CEM(policy.p, 256, 32, 6, predict=policy._adapter.rollout)
    for key in [*METHODS, "repeat-500"]:
        if key in ("frozen", "repeat-500") and seed != 0:
            continue
        if key == "repeat-500":
            if args.reference is None:
                continue
            load_repeat(policy, args)
        else:
            policy.switch(key)
            if key != "frozen":
                assert policy.manifest[key]["episode"] == 16
        active = policy.correction if key == "correction" else None
        hashes = names_digest(policy.p, active)
        path = args.output / key / f"run{seed}.json"
        data = dict(
            task="cube",
            shift=SHIFT,
            method=key,
            run=seed,
            budgets={"small": [32, 4, 3], "large": [256, 32, 6]},
            parameters=hashes,
            rows=[],
        )
        if path.exists():
            prior = json.loads(path.read_text())
            assert all(prior[k] == v for k, v in data.items() if k != "rows")
            data = prior
        solvers = {
            "small": policy.corrected if active else policy.normal,
            "large": extended_corrected if active else extended,
        }
        for base in range(len(data["rows"]), args.n, 4):
            ids = list(range(1000000 + base, 1000004 + base))
            data["rows"].extend(evaluate_group(task, policy, key, ids, solvers))
            if base + 4 == args.n:
                assert hashes == names_digest(policy.p, active)
            write_json(path, data)
            if base + 4 in (8, 32, 64, 100):
                print(key, seed, base + 4, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--n", type=int, default=100, choices=[8, 100])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    assert (args.reference is None) == (args.replay is None)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    for seed in args.seeds:
        run(args, seed)
