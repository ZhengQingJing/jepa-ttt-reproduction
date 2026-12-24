"""Hold fifteen plans fixed. Replace only the early JEPA-TTT proposal.

Both selectors score both candidate sets. The simulator then measures the
new plan and independently replays the plans selected by the two judges.
Use the public records directly or export the same .npz pools from them.
"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tasks import ROOT, Task, write_json
from common import amp
from rank import METHODS, Policy, process, reset_context
from run_jepa import generator

JUDGES = ("frozen", "dense-replay")
SLOT = METHODS.index("dense-replay")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pool_arrays(folder, state):
    if "commands" in state:
        return (
            np.asarray(state["prefix"], np.float32),
            np.asarray(state["commands"], np.float32),
            np.asarray(state["block_scores"], np.float64),
        )
    with np.load(folder / f"seed-{state['seed']}.npz", allow_pickle=False) as bank:
        return bank["prefix"], bank["candidates"], bank["scores"]


def reset(task, h, state, pre):
    env, obs = reset_context(task, h, state["seed"], pre)
    if hashlib.sha256(np.stack(obs).tobytes()).hexdigest() != state["context_sha"]:
        env.close()
        raise ValueError("Could not restore all three context frames")
    return env, obs


@torch.no_grad()
def estimate(policy, z, previous, plans):
    with amp():
        latent = policy.p.rollout(
            z.repeat_interleave(16, 0), previous.repeat_interleave(16, 0), plans.flatten(0, 1)
        )
        values = policy.p.head(latent).squeeze(-1).float()
        return (values * policy.plan.discount).sum(-1).view(-1, 16).cpu().numpy()


@torch.no_grad()
def run(args, h, run_id):
    folder = args.inputs / "rank/two" / h / f"run{run_id}"
    short = load(folder / "ranking.json")
    reference = load(args.inputs / f"diagnostics/long-{h}-{run_id}.json")
    cfg = short["config"]
    assert short["complete"] and cfg["trained_episodes"] == 16 and cfg["seed"] == run_id
    assert (cfg["samples"], cfg["elites"], cfg["iterations"], cfg["discount"]) == (256, 32, 6, 0.99)
    assert cfg["order"] == list(METHODS) and len(short["states"]) == 32
    assert reference["candidate_source"] == cfg
    assert [r["seed"] for r in short["states"]] == [r["seed"] for r in reference["states"]]
    settings = SimpleNamespace(
        seed=run_id,
        shift=h,
        samples=256,
        elites=32,
        iterations=6,
        eager=False,
        archived_two=args.models / h / f"run{run_id}/predictor.pt",
    )
    task = Task("two")
    controller = Policy(task, folder, settings, methods=JUDGES)
    weights = controller.manifest["dense-replay"]["final"]
    for k in ("encoder", "projector", "reward"):
        assert weights[k] == controller.base[k]
    rows = []
    for i in range(0, 32, 4):
        states = short["states"][i : i + 4]
        controls = reference["states"][i : i + 4]
        originals = [pool_arrays(folder, r) for r in states]
        pre = np.stack([a[0] for a in originals])
        old = torch.as_tensor(np.stack([a[1] for a in originals]), device="cuda")
        assert old.shape == (4, 16, 5, 10)
        prev = torch.as_tensor(pre, device="cuda").flatten(2)
        frames = []
        for st, prefix in zip(states, pre):
            env, obs = reset(task, h, st, prefix)
            env.close()
            frames.extend(obs)

        # Reproduce the frozen proposal first. The planner is blind to the
        # later choice of scorer and to all realized candidate returns.
        for judge in JUDGES:
            controller.switch(judge)
            z = controller.latent(frames).view(len(states), 3, -1)
            new = controller.plan.plan(
                z, prev, [generator(r["seed"] + 301) for r in states], return_all=True
            )
            if judge == "frozen":
                torch.testing.assert_close(new, old[:, 0], rtol=0, atol=1e-6)
        replacement = old.clone()
        replacement[:, SLOT] = new
        keep = [k for k in range(16) if k != SLOT]
        assert torch.equal(old[:, keep], replacement[:, keep])
        predictions = {}
        for judge in JUDGES:
            controller.switch(judge)
            z = controller.latent(frames).view(len(states), 3, -1)
            a, b = [estimate(controller, z, prev, x) for x in (old, replacement)]
            expected = (
                [s["methods"]["frozen"]["predicted"] for s in states]
                if judge == "frozen"
                else [r["predicted500"] for r in controls]
            )
            np.testing.assert_allclose(a, np.asarray(expected), rtol=0, atol=1e-5)
            np.testing.assert_array_equal(a.argmax(axis=1), np.argmax(expected, axis=1))
            np.testing.assert_allclose(a[:, keep], b[:, keep], rtol=0, atol=1e-5)
            predictions[judge] = (a, b)

        for j, state in enumerate(states):
            # Now replay the replacement, both original selections and any
            # retained plans picked from the modified candidate set.
            early_picks = {int(a[j].argmax()) for a, _ in predictions.values()}
            late_picks = {int(b[j].argmax()) for _, b in predictions.values()}
            selected = sorted(early_picks | (late_picks - {SLOT}))
            prefix, commands, scores = originals[j]
            verified = []
            for idx in selected:
                env, _ = reset(task, h, state, prefix)
                try:
                    _, values, _, _ = process(env, commands[idx], True)
                    np.testing.assert_allclose(values, scores[idx], atol=1e-8, rtol=0)
                    verified.append(idx)
                finally:
                    env.close()
            action = new[j].cpu().numpy()
            env, _ = reset(task, h, state, prefix)
            try:
                _, outcome, _, steps = process(env, action, True)
            finally:
                env.close()
            judge_scores = {
                k: {"before": a[j].tolist(), "after": b[j].tolist()}
                for k, (a, b) in predictions.items()
            }
            rows.append(
                dict(
                    seed=state["seed"],
                    context_sha=state["context_sha"],
                    proposal=action.tolist(),
                    scores=outcome,
                    steps=steps,
                    verified=verified,
                    predictions=judge_scores,
                )
            )
        print("checked", h, run_id, len(rows), flush=True)
    result = dict(
        task="two",
        shift=h,
        seed=run_id,
        slot=SLOT,
        source_episodes=16,
        replacement_episodes=500,
        source_parameters=controller.base,
        adapted_parameters=weights,
        states=rows,
    )
    target = args.out / "proposal-swap" / h / f"run{run_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, result)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    p.add_argument("--models", type=Path, default=ROOT / "runs/reference/two")
    p.add_argument("--out", type=Path, default=ROOT / "runs/v2")
    p.add_argument("--shifts", nargs="+", choices=("grid", "wave"), default=["grid", "wave"])
    p.add_argument("--seeds", nargs="+", type=int, choices=[0, 1, 2], default=[0, 1, 2])
    options = p.parse_args()
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(1)
    for shift in options.shifts:
        for seed in options.seeds:
            run(options, shift, seed)
