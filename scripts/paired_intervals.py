"""Uncertainty for paired changes on the very same simulated states.

The resampling unit is the state, not a plan pair. Resample states within
a fixed run, then give runs equal weight. The intervals are conditional on
these particular training runs and candidate pools. They do not measure
training-seed uncertainty or support unqualified cross-task statements.
"""

import argparse
import csv
from pathlib import Path
import json
import numpy as np
from collections import defaultdict


def mean_interval(groups, rng, draws):
    usable = [np.asarray(v, np.float64) for v in groups if len(v)]
    if not usable:
        return (0, 0, None, None, None)
    reps = []
    for x in usable:
        indices = rng.integers(0, len(x), (draws, len(x)))
        reps.append(x[indices].mean(axis=1))
    lo, hi = np.quantile(np.stack(reps).mean(axis=0), [0.025, 0.975])
    return (len(usable), sum(map(len, usable)), np.mean([x.mean() for x in usable]), lo, hi)


def main(args):
    samples = defaultdict(list)
    seen = set()
    for path in sorted((args.inputs / "rank").glob("*/*/run*/ranking.json")):
        data = json.loads(path.read_text())
        if not data["complete"]:
            continue
        cfg = data["config"]
        key = (cfg["task"], cfg["shift"])
        for state in data["states"]:
            identifier = (key, state["seed"])
            if identifier in seen:
                raise ValueError(("Duplicate evaluation state seed", identifier))
            seen.add(identifier)
        for mode in cfg["order"]:
            if mode == "frozen":
                continue
            for metric in ("selected_return", "accuracy", "own_plan_return", "reward_mse"):
                paired = []
                for state in data["states"]:
                    row = state["methods"]
                    a, b = row[mode][metric], row["frozen"][metric]
                    if a is not None and b is not None:
                        paired.append(a - b)
                samples[(*key, mode, metric)].append(paired)
    for path in sorted((args.inputs / "diagnostics").glob("long-*.json")):
        d = json.loads(path.read_text())
        task, shift = d.get("task", "two"), d["shift"]
        for baseline in ("frozen", "short"):
            for metric in ("selected_return", "accuracy"):
                paired = []
                for state in d["states"]:
                    a, b = state["archived500"][metric], state[baseline][metric]
                    if a is not None and b is not None:
                        paired.append(a - b)
                samples[(task, shift, "500-vs-" + baseline, metric)].append(paired)
    # Compare two changes from each condition's own frozen initialization.
    # The same normalized commands need not be executed after replanning.
    for path in sorted(
        (args.inputs / "pusht-paired/bounded").glob("pusht/action/dense-replay/run*/result.json")
    ):
        other = (
            args.inputs
            / "pusht-paired/raw"
            / path.relative_to(args.inputs / "pusht-paired/bounded")
        )
        if not other.exists():
            continue
        bounded, raw = json.loads(path.read_text()), json.loads(other.read_text())
        if not (bounded["complete"] and raw["complete"]):
            continue
        assert bounded["config"]["seed"] == raw["config"]["seed"]
        assert bounded["initial"] == raw["initial"]
        assert bounded["config"]["bound_rotated_target"] and not raw["config"].get(
            "bound_rotated_target"
        )
        pair = []
        for trial in [bounded, raw]:
            check = trial["checkpoints"]
            for p in (check[0], check[-1]):
                assert [r["seed"] for r in p["eval"]["episodes"]] == list(range(1000000, 1000032))
            pair.append(
                np.array(
                    [[r["score"] for r in p["eval"]["episodes"]] for p in (check[0], check[-1])]
                )
            )
        diff = pair[0] - pair[1]
        samples[("pusht", "action", "bounded-vs-raw", "endpoint")].append(diff[1])
        samples[("pusht", "action", "bounded-vs-raw", "net_change")].append(diff[1] - diff[0])
    rng = np.random.default_rng(220122)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "shift",
                "contrast",
                "metric",
                "state_groups",
                "eligible_states",
                "mean_delta",
                "conditional_lo",
                "conditional_hi",
            ]
        )
        for key, groups in sorted(samples.items()):
            writer.writerow([*key, *mean_interval(groups, rng, args.draws)])
    print("Resampled", len(seen), "states and", len(samples), "contrast/metric pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    main(parser.parse_args())
