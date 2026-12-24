"""Change CEM search at test time without changing the adapted weights.

The initial eight starts replicate the pilot. The remaining 92 are held
apart from the choice to investigate the pilot, within the same public
evaluation suite. Use the extra two cells of the factorial on the first
eight only. No simulator score or privileged state reaches the planner.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tasks import ROOT, Task, write_json
from adapt import names_digest
from cem import CEM
from rank import Policy
from run_jepa import evaluate

METHODS = ("frozen", "dense-replay", "action-only", "correction")
SHIFTS = {"cube": "quadratic", "two": "grid"}


def frozen_scores(task):
    if task == "two":
        ref = ROOT / "results/two-room-grid/frozen/frozen.json"
        return json.loads(ref.read_text())["grid"]["episodes"]["end_score"]
    ref = ROOT / "results/additional/cube/quadratic/frozen.json"
    return [r["score"] for r in json.loads(ref.read_text())["evaluations"]["quadratic"]["episodes"]]


def evaluate_seed(task, args, seed):
    shift = SHIFTS[args.task]
    folder = args.models / args.task / shift
    destination = args.output / args.task / shift / f"run{seed}"
    opts = SimpleNamespace(seed=seed, samples=32, elites=4, iterations=3, eager=False)
    methods = METHODS
    if args.reference is not None:
        if task.key == "two":
            opts.shift = shift
            opts.archived_two = args.reference / f"run{seed}/predictor.pt"
            policy = Policy(task, folder, opts, methods=("frozen", "dense-replay"))
            policy.switch("dense-replay")
            path = ROOT / f"results/two-room-grid/run{seed}/ttt.json"
            record = json.loads(path.read_text())["checkpoints"][-1]
            archived = record["eval"]["episodes"]["end_score"]
            methods = ("archive-500",)
        else:
            from search_rollout import load_repeat

            if seed != 0:
                return
            policy = Policy(task, folder, opts, methods=("frozen",))
            load_repeat(policy, args)
            methods = ("repeat-500",)
    else:
        policy = Policy(task, folder, opts, methods=METHODS)
        frozen = json.loads((folder / "frozen.json").read_text())["eval"]
    for m in methods:
        if m == "frozen" and seed != 0:
            continue
        expected = None
        if args.reference is None:
            policy.switch(m)
        if m == "frozen":
            expected = frozen
        elif args.reference is None:
            log = policy.manifest[m]
            assert log["episode"] == 16 and log["config"]["mode"] == m
            assert log["config"]["samples"] == 32 and log["config"]["iterations"] == 3
            expected = log["checkpoints"][-1]["eval"]
        original = names_digest(policy.p, policy.correction if m == "correction" else None)
        for samples, iters in [(32, 3), (256, 6), (32, 6), (256, 3)]:
            count = 100 if (samples, iters) in [(32, 3), (256, 6)] and args.extend else 8
            path = destination / m / f"n{samples}-i{iters}.json"
            results = dict(
                task=args.task,
                shift=shift,
                method=m,
                seed=seed,
                parameters=original,
                samples=samples,
                elites=samples // 8,
                iterations=iters,
                horizon=5,
                training_episodes=0
                if m == "frozen"
                else (500 if args.reference is not None else 16),
                episodes=[],
            )
            if path.exists():
                prior = json.loads(path.read_text())
                # Earlier files assigned the short-run label to both reference
                # modes. Repair only after matching every other field and hash.
                legacy = (
                    results["training_episodes"] == 500 and prior.get("training_episodes") == 16
                )
                if legacy:
                    prior["training_episodes"] = 500
                if any(prior.get(k) != v for k, v in results.items() if k != "episodes"):
                    raise ValueError("Prior result uses a different model or evaluation setting")
                if legacy:
                    write_json(path, prior)
                results = prior
            if len(results["episodes"]) >= count:
                continue
            fn = policy._adapter.rollout if m == "correction" else None
            planner = CEM(policy.p, samples, samples // 8, iters, True, fn)
            for start in range(len(results["episodes"]), count, 4):
                block = evaluate(task, planner, shift, 4, 4, 1000000 + start)["episodes"]
                assert len(block) == 4
                if expected is not None and start < 8 and (samples, iters) == (32, 3):
                    for row, rec in zip(block, expected["episodes"][start : start + 4]):
                        assert (row["seed"], row["success"], row["steps"]) == (
                            rec["seed"],
                            rec["success"],
                            rec["steps"],
                        )
                        np.testing.assert_allclose(row["score"], rec["score"], rtol=0, atol=1e-7)
                if (samples, iters) == (256, 6) and m in ("frozen", "archive-500"):
                    ref = frozen_scores(args.task) if m == "frozen" else archived
                    np.testing.assert_allclose(
                        [row["score"] for row in block],
                        ref[start : start + 4],
                        atol=1e-7,
                        rtol=0,
                    )
                results["episodes"].extend(block)
                if start + 4 < count:
                    write_json(path, results)
            assert (
                names_digest(policy.p, policy.correction if m == "correction" else None) == original
            )
            write_json(path, results)
            print(
                args.task,
                seed,
                m,
                samples,
                iters,
                count,
                np.mean([r["score"] for r in results["episodes"]]),
                flush=True,
            )
            del planner
            torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=SHIFTS)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--extend",
        action="store_true",
        help="Run the two primary settings on 92 additional starts.",
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument(
        "--reference",
        type=Path,
        help="Rescore only the episode-500 models. Pass a Two-Room run directory group or a Cube predictor file.",
    )
    ap.add_argument("--replay", type=Path, help="Metadata with the saved Cube predictor digest.")
    args = ap.parse_args()
    if (args.task == "cube" and args.reference is not None) != (args.replay is not None):
        ap.error("Cube reference evaluation requires its matching --replay file.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    task = Task(args.task)
    for seed in args.seeds:
        evaluate_seed(task, args, seed)
