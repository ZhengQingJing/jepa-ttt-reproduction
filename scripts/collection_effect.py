"""Compare two data-collection budgets under both evaluation budgets.

All four observations for a start share the same initial image seed.
Compute contrasts before resampling, retaining the pairing across policies.
"""

import csv
import json
from pathlib import Path

import numpy as np

from audit_search import validate
from audit_v2 import new_trial, validate_eval

TASKS = (("cube", "quadratic"), ("two", "grid"))
METHODS = ("dense-replay", "action-only", "correction")
CHANGED = {
    "dense-replay": ["action_encoder", "pred_proj", "predictor"],
    "action-only": ["action_encoder"],
    "correction": ["correction"],
}


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def measures(rows):
    return np.asarray([[r["score"], float(r["success"])] for r in rows], np.float64)


def training(record, task, shift, method, seed, large):
    new_trial(record)
    c = record["config"]
    assert (c["task"], c["shift"], c["mode"], c["seed"]) == (task, shift, method, seed)
    assert (c["episodes"], c["period"], c["chunk"], c["planner_horizon"], c["block_size"]) == (
        16,
        16,
        4,
        5,
        5,
    )
    assert (c["samples"], c["elites"], c["iterations"], c["eval_n"]) == (
        (256, 32, 6, 100) if large else (32, 4, 3, 8)
    )
    assert sorted(record["changed"]) == CHANGED[method]
    point = record["checkpoints"][-1]
    assert (point["episode"], point["updates"], point["dense"], point["windows_seen"]) == (
        16,
        8,
        512,
        512,
    )
    assert [r["total_updates"] for r in record["online"]] == [(i + 1) // 2 for i in range(16)]


def paired_cells(inputs, task, shift, method, seed):
    # The original 16-episode trials were re-evaluated on the full 100 starts
    # in the frozen-weight CEM sweep. Its audit checks hashes and pilot scores.
    sweep = validate(inputs, task, shift, method, seed)
    sub = Path(task) / shift / method / f"run{seed}"
    a = load(inputs / "paired" / sub / "result.json")
    b = load(inputs / "collection-budget" / sub / "result.json")
    training(a, task, shift, method, seed, False)
    training(b, task, shift, method, seed, True)
    assert a["initial"] == b["initial"]
    assert [r["seed"] for r in a["online"]] == [r["seed"] for r in b["online"]]
    fields = {"samples", "iterations", "elites", "eval_n", "save_period"}
    assert {k: v for k, v in a["config"].items() if k not in fields} == {
        k: v for k, v in b["config"].items() if k not in fields
    }
    base = load(inputs / "collection-budget" / task / shift / "frozen.json")
    assert base["spec"]["hashes"] == {k: v for k, v in b["initial"].items() if k != "correction"}
    assert b["checkpoints"][0]["eval"] == base["eval"]
    # Keep both tests of each collector on exactly the same saved model.
    alternate = load(inputs / "collection-budget" / sub / "eval-small.json")
    assert (alternate["task"], alternate["shift"], alternate["method"], alternate["seed"]) == (
        task,
        shift,
        method,
        seed,
    )
    assert alternate["training_episodes"] == 16 and alternate["parameters"] == b["final"]
    assert alternate["budget"] == [32, 4, 3]
    validate_eval(alternate["eval"], 100, task)
    cells = {
        "ss": np.stack(sweep[32, 3], axis=1),
        "sl": np.stack(sweep[256, 6], axis=1),
        "ls": measures(alternate["eval"]["episodes"]),
        "ll": measures(b["checkpoints"][-1]["eval"]["episodes"]),
    }
    for v in cells.values():
        assert v.shape == (100, 2) and np.isfinite(v).all()
    return cells


def summary(task, shift, method, runs):
    assert len(runs) == 3
    row = dict(task=task, shift=shift, method=method, runs=3, starts=100)
    # Draw the same fixed start IDs for each contrast. Training seeds are
    # averaged at each start and never counted as additional independent starts.
    draw = np.random.default_rng(20683).integers(0, 100, size=(10000, 100))
    for idx, metric in enumerate(["score", "hit"]):
        cells = {k: np.stack([r[k][:, idx] for r in runs]) for k in ["ss", "sl", "ls", "ll"]}
        for k, x in cells.items():
            row[f"{metric}_{k}"] = x.mean()
        delta = {
            "collect_small_eval": cells["ls"] - cells["ss"],
            "collect_large_eval": cells["ll"] - cells["sl"],
            "eval_small_collect": cells["sl"] - cells["ss"],
            "eval_large_collect": cells["ll"] - cells["ls"],
        }
        delta["interaction"] = delta["collect_large_eval"] - delta["collect_small_eval"]
        np.testing.assert_allclose(
            delta["interaction"],
            delta["eval_large_collect"] - delta["eval_small_collect"],
            rtol=0,
            atol=1e-12,
        )
        for k, x in delta.items():
            col = f"{metric}_{k}"
            row[col] = x.mean()
            row[col + "_lo"], row[col + "_hi"] = np.quantile(
                x.mean(0)[draw].mean(1), [0.025, 0.975]
            )
            for i, v in enumerate(x.mean(axis=1)):
                row[col + f"_run{i}"] = v
    return row


def build_collection(inputs, table):
    rows = []
    for task, shift in TASKS:
        if not (inputs / "collection-budget" / task / shift).is_dir():
            continue
        for method in METHODS:
            runs = [paired_cells(inputs, task, shift, method, n) for n in range(3)]
            rows.append(summary(task, shift, method, runs))
    if not rows:
        return
    with table.open("w", encoding="utf8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Verified {len(rows)} budget comparisons, 3 seeds and 100 paired starts per comparison.")


if __name__ == "__main__":
    from argparse import ArgumentParser

    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run with Python assertions enabled.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    build_collection(args.inputs, args.out)
