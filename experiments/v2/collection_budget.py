"""Re-evaluate the large-collection models with the short CEM budget.

The 16-episode deployment already evaluated these exact parameters at the
larger budget on the same 100 starts. Keep this paired test read-only.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from adapt import names_digest
from rank import Policy
from run_jepa import evaluate
from search_budget import METHODS, SHIFTS
from tasks import Task, write_json


def run(task, root, seed):
    shift = SHIFTS[task.key]
    directory = root / task.key / shift
    settings = SimpleNamespace(seed=seed, samples=32, elites=4, iterations=3, eager=False)
    scoring = Policy(task, directory, settings, methods=METHODS)
    for method in METHODS[1:]:
        source = scoring.manifest[method]
        config = source["config"]
        assert (config["samples"], config["elites"], config["iterations"]) == (256, 32, 6)
        assert (config["eval_n"], config["chunk"], config["mode"]) == (100, 4, method)
        assert source["episode"] == 16 and source["updates"] == 8
        dest = directory / method / f"run{seed}/eval-small.json"
        scoring.switch(method)
        correction = scoring.correction if method == "correction" else None
        if dest.exists():
            saved = json.loads(dest.read_text())
            if (
                saved["parameters"] != source["final"]
                or len(saved["eval"]["episodes"]) != 100
                or saved["budget"] != [32, 4, 3]
                or saved["seed"] != seed
                or saved["method"] != method
                or saved["shift"] != shift
            ):
                raise ValueError("Mismatched prior evaluation")
            continue
        assessment = evaluate(task, scoring.plan, shift, 100, 4)
        assert names_digest(scoring.p, correction) == source["final"]
        assert [r["seed"] for r in assessment["episodes"]] == list(range(1000000, 1000100))
        result = dict(
            task=task.key,
            shift=shift,
            method=method,
            seed=seed,
            training_episodes=16,
            parameters=source["final"],
            budget=[32, 4, 3],
            eval=assessment,
        )
        write_json(dest, result)
        print(task.key, method, seed, assessment["mean"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SHIFTS)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    task = Task(args.task)
    for seed in args.seeds:
        run(task, args.models, seed)
