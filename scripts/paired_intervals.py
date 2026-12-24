"""Uncertainty for paired changes on the very same simulated states.

The resampling unit is the state, not a plan pair. Resample states within
a fixed run, then give runs equal weight. The intervals are conditional on
these particular training runs and candidate pools. They do not measure
training-seed uncertainty or support unqualified cross-task statements.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import json
import numpy as np
from collections import defaultdict


def interval_rng(task, shift, comparison, metric):
    """Give repeated reports of the same contrast identical bootstrap draws."""
    if comparison == "matched500-vs-frozen":
        comparison = "500-vs-frozen"
    if comparison == "archive-500":
        comparison = "500-vs-frozen"
    metric = {
        "selected": "selected_return",
        "regret": "selected_return",
        "own": "own_plan_return",
    }.get(metric, metric)
    key = (task, shift, comparison, metric)
    salt = hashlib.sha256(("/".join(key) + "/220122").encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(salt, "big"))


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


def read_curve(path, task):
    data = json.loads(path.read_text())
    if not data.get("complete", True):
        return None
    checkpoints = data["checkpoints"]
    if [q["episode"] for q in checkpoints] != list(range(0, 501, 50)):
        return None
    scores, hits = [], []
    for point in checkpoints:
        rows = point["eval"]["episodes"]
        if isinstance(rows, dict):
            assert task == "two"
            ids = rows["seeds"]
            scores.append(rows["end_score"])
            hits.append(rows["success"])
        else:
            ids = [r["seed"] for r in rows]
            scores.append([r["score"] for r in rows])
            hits.append([r["success"] for r in rows])
        assert ids == list(range(1000000, 1000100))
    scores = np.asarray(scores, np.float64)
    return {
        "score": scores[-1],
        "initial": scores[0],
        # Paired change within the task: evaluation i always has the same start.
        "gain": scores[-1] - scores[0],
        "goal_hit": np.asarray(hits[-1], np.float64),
        "auc": ((scores[1:] + scores[:-1]) * 0.05).sum(axis=0),
    }


def paired_controllers(inputs, samples):
    """Use the same three runs and the same 100 evaluation starts throughout."""
    original = Path(__file__).resolve().parents[1] / "results"
    for task, shifts in (
        ("two", ["grid", "wave"]),
        ("reacher", ["joint-phase", "harmonic"]),
        ("cube", ["quadratic", "delayed"]),
        ("pusht", ["action", "contact"]),
    ):
        for shift in shifts:
            archived = (
                original / ("two-room-" + shift)
                if task == "two"
                else original / "additional" / task / shift
            )
            runs = {}
            for name, sub, method in [
                ("ppo", "formal-ppo", ""),
                ("fixed", "ppo-fixed", ""),
                ("fowm", "formal-fowm", "fowm"),
                ("action-only", "formal", "action-only"),
                ("correction", "formal", "correction"),
                ("full", "formal", "full"),
                ("sparse-replay", "formal", "sparse-replay"),
                ("ada-retained", "formal", "ada-retained"),
            ]:
                files = [
                    inputs / sub / task / shift / method / f"run{i}" / "result.json"
                    for i in range(3)
                ]
                if not all(f.is_file() for f in files):
                    continue
                raw = [read_curve(f, task) for f in files]
                if all(x is not None for x in raw):
                    runs[name] = raw
            if not runs:
                continue
            jepa = [read_curve(archived / f"run{i}" / "ttt.json", task) for i in range(3)]
            for name, rows in runs.items():
                if name == "fixed" and "ppo" not in runs:
                    continue
                label = "ppo-vs-fixed" if name == "fixed" else "ttt-vs-" + name
                left = runs["ppo"] if name == "fixed" else jepa
                for metric in ("score", "goal_hit", "auc", "initial", "gain"):
                    samples[(task, shift, label, metric)] = [
                        a[metric] - b[metric] for a, b in zip(left, rows)
                    ]


def paired_projection(inputs, samples):
    """AdaJEPA uses 300 distinct starts and reloads the source for each."""
    from benchmark_index import SHIFTS

    original = Path(__file__).resolve().parents[1] / "results/additional/episodic-baseline"
    for task, shift, *_ in SHIFTS:
        groups = []
        for seed in range(3):
            rows = []
            fingerprints = []
            for suffix in ("trainable", "frozen"):
                path = (
                    original / shift / suffix / f"run{seed}.json"
                    if task == "two"
                    else inputs
                    / "formal"
                    / task
                    / shift
                    / f"ada-{suffix}"
                    / f"run{seed}/result.json"
                )
                if not path.exists():
                    break
                run = json.loads(path.read_text())
                if task == "two":
                    assert (run["seed"], run["shift"]) == (seed, shift)
                    batch = run["episodes"]
                else:
                    if not run.get("complete"):
                        break
                    cfg = run["config"]
                    assert (cfg["seed"], cfg["task"], cfg["shift"], cfg["mode"]) == (
                        seed,
                        task,
                        shift,
                        "ada-" + suffix,
                    )
                    fingerprints.append(run["initial"])
                    assert set(run["changed"]) == (
                        {"predictor", "projector"} if suffix == "trainable" else {"predictor"}
                    )
                    batch = run["episodic"]["episodes"]
                starts = [r["seed"] for r in batch]
                assert starts == list(range(1000000 + 10000 * seed, 1000100 + 10000 * seed))
                key = "end_score" if task == "two" else "score"
                rows.append(
                    np.array([[r[key], float(r["success"])] for r in batch], dtype=np.float64)
                )
            if len(rows) != 2:
                break
            if fingerprints:
                assert fingerprints[0] == fingerprints[1]
            groups.append(rows[0] - rows[1])
        if len(groups) == 3:
            for j, metric in enumerate(("score", "goal_hit")):
                samples[(task, shift, "ada-projection", metric)] = [x[:, j] for x in groups]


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
    # Keep the candidates fixed also when comparing long-trained controls.
    for path in sorted((args.inputs / "diagnostics").glob("rescore-*.json")):
        d = json.loads(path.read_text())
        task, shift, seed = d["task"], d["shift"], d["seed"]
        report = args.inputs / "rank" / task / shift / f"run{seed}" / "ranking.json"
        bank = json.loads(report.read_text())
        assert bank["complete"] and d["training_episodes"] == 500
        assert [x["seed"] for x in bank["states"]] == [x["seed"] for x in d["rows"]]
        for state, source in zip(d["rows"], bank["states"]):
            y = np.asarray(source["actual"], np.float64)
            i, j = np.triu_indices(len(y), k=1)
            eligible = np.abs(y[i] - y[j]) > 1e-6
            for method, stats in state["scores"].items():
                pred = np.asarray(stats["predicted"])
                if method == "frozen":
                    np.testing.assert_allclose(
                        pred, source["methods"]["frozen"]["predicted"], atol=1e-5, rtol=0
                    )
                assert len(pred) == len(y) == 16 and np.isfinite(pred).all()
                assert int(np.argmax(pred)) == stats["chosen"]
                np.testing.assert_allclose(y[stats["chosen"]], stats["selected_return"])
                np.testing.assert_allclose(y.max() - y[stats["chosen"]], stats["regret"])
                if eligible.any():
                    ok = (y[i] - y[j]) * (pred[i] - pred[j]) > 0
                    np.testing.assert_allclose(ok[eligible].mean(), stats["accuracy"])
        for mode in d["summary"]:
            if mode == "dense-replay":
                continue
            for metric in ("accuracy", "selected_return"):
                paired = []
                for item in d["rows"]:
                    a = item["scores"]["dense-replay"][metric]
                    b = item["scores"][mode][metric]
                    if a is not None and b is not None:
                        paired.append(a - b)
                samples[(task, shift, "matched500-vs-" + mode, metric)].append(paired)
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
    for path in sorted(
        (args.inputs / "bounded500/pusht/action/dense-replay").glob("run*/result.json")
    ):
        trial = json.loads(path.read_text())
        if not trial["complete"]:
            continue
        c = trial["config"]
        assert c["bound_rotated_target"] and c["eval_n"] == 100 and c["episodes"] == 500
        ref = Path(__file__).resolve().parents[1] / "results/additional/pusht/action"
        record = json.loads((ref / ("run" + str(c["seed"])) / "ttt.json").read_text())
        endpoints = []
        for run in (trial, record):
            pts = run["checkpoints"]
            assert pts[-1]["updates"] == 2203
            rows = [p["eval"]["episodes"] for p in (pts[0], pts[-1])]
            for r in rows:
                assert [v["seed"] for v in r] == list(range(1000000, 1000100))
            endpoints.append(np.array([[v["score"] for v in r] for r in rows]))
        gap = endpoints[0] - endpoints[1]
        samples[("pusht", "action", "bounded-vs-raw-500", "endpoint")].append(gap[1])
        samples[("pusht", "action", "bounded-vs-raw-500", "net_change")].append(gap[1] - gap[0])
    paired_controllers(args.inputs, samples)
    paired_projection(args.inputs, samples)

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
            # A fixed salt per cell keeps already-reported intervals stable as
            # more independent comparisons are added to the snapshot.
            rng = interval_rng(*key)
            if key[2].startswith(("bounded-vs-", "ttt-vs-", "ppo-vs-")):
                # Held-out starts recur across the three deployment runs.
                # Resample a start together with ALL its paired evaluations.
                groups_mean = np.stack(groups).mean(axis=0)
                _, count, value, lo, hi = mean_interval([groups_mean], rng, args.draws)
                writer.writerow([*key, len(groups), count, value, lo, hi])
            else:
                writer.writerow([*key, *mean_interval(groups, rng, args.draws)])
    print("Resampled", len(seen), "states and", len(samples), "contrast/metric pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    main(parser.parse_args())
