"""Re-evaluate new checkpoints on a replay-verified, unchanged plan bank.

Only the input observations and action blocks are used for prediction.
Pool outcomes were logged before these weights were loaded. A finite set
of proposals can test ranking quality but cannot measure search quality
of a new planner which was not used to propose those plans.
"""

import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

from tasks import Task, write_json, SHIFTS
from common import amp
from rank import Policy, reset_context, rank_metrics, METHODS


def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    task = Task(args.task)
    folder = Path(args.pool) / args.task / args.shift / f"run{args.seed}"
    pool = json.loads((folder / "ranking.json").read_text())
    assert pool["complete"] and pool["config"]["seed"] == args.seed
    args.samples = pool["config"]["samples"]
    args.elites = pool["config"]["elites"]
    args.iterations = pool["config"]["iterations"]
    args.eager = True
    methods = ["frozen"] + args.methods
    policy = Policy(task, args.models / args.task / args.shift, args, methods=methods)
    assert {v["episode"] for v in policy.manifest.values()} == {500}
    summary = {}
    data = []
    for first in range(0, len(pool["states"]), 4):
        states = pool["states"][first : first + 4]
        frames = []
        prefix = []
        candidates = []
        for it in states:
            bank = np.load(folder / f"seed-{it['seed']}.npz")
            env, observed = reset_context(task, args.shift, it["seed"], bank["prefix"])
            env.close()
            assert hashlib.sha256(np.stack(observed).tobytes()).hexdigest() == it["context_sha"]
            np.testing.assert_allclose(
                bank["scores"] @ np.power(0.99, np.arange(1, 6)), it["actual"]
            )
            prefix.append(bank["prefix"])
            candidates.append(bank["candidates"])
            frames.extend(observed)
        old = torch.as_tensor(np.stack(prefix), device="cuda").flatten(2).repeat_interleave(16, 0)
        plans = torch.as_tensor(np.stack(candidates), device="cuda").flatten(0, 1)
        group = [dict(seed=int(r["seed"]), scores={}) for r in states]
        for method in methods:
            policy.switch(method)
            with torch.no_grad(), amp():
                z = policy.latent(frames).reshape(len(states), 3, 192).repeat_interleave(16, 0)
                fn = policy._adapter.rollout if method == "correction" else policy.p.rollout
                pred = fn(z, old, plans)
                scale = 10 if task.key == "pusht" else 1
                y = policy.p.head(pred).squeeze(-1).float() / scale
                returns = (y * policy.plan.discount).sum(1).view(-1, 16).cpu().numpy()
            for i, it in enumerate(states):
                if method == "frozen":
                    np.testing.assert_allclose(
                        returns[i], it["methods"]["frozen"]["predicted"], rtol=0, atol=1e-5
                    )
                rec = rank_metrics(returns[i], np.asarray(it["actual"]))
                rec["predicted"] = returns[i].tolist()
                group[i]["scores"][method] = rec
        data.extend(group)
    for method in methods:
        row = [r["scores"][method] for r in data]
        summary[method] = {}
        for k in ("accuracy", "regret", "selected_return"):
            vals = [r[k] for r in row if r[k] is not None]
            summary[method][k] = float(np.mean(vals)) if vals else None
    write_json(
        args.out,
        dict(
            task=args.task,
            shift=args.shift,
            seed=args.seed,
            training_episodes=500,
            proposal_source=pool["config"],
            rows=data,
            summary=summary,
        ),
    )
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=SHIFTS)
    ap.add_argument("shift")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", choices=METHODS[1:], required=True)
    ap.add_argument("--archived-two", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args())
