"""Independently reconstruct plan ordering and regret from replayed scores."""

import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean


def equal(a, b):
    if not math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-8):
        raise ValueError((a, b))


def audit(file):
    d = json.loads(file.read_text())
    if not d["complete"]:
        return []
    cfg = d["config"]
    models = cfg["order"]
    states = d["states"]
    assert len({r["seed"] for r in states}) == len(states) == cfg["states"]
    assert not set(d["excluded"]).intersection(r["seed"] for r in states)
    assert len(models) == 7 and len(set(models)) == 7
    rows = []
    for item in states:
        real = item["actual"]
        assert len(real) == 16 == item["replay_checks"]
        assert len(item["context_sha"]) == 64
        assert all(math.isfinite(v) and 0 <= v <= 5.00001 for v in real)
        good_pairs = [
            (i, j) for i, j in combinations(range(16), 2) if abs(real[i] - real[j]) > 1e-6
        ]
        equal(max(real), item["best"])
        for k, name in enumerate(models):
            row = item["methods"][name]
            scores = row["predicted"]
            assert len(scores) == 16 and all(math.isfinite(v) for v in scores)
            chosen = max(range(16), key=scores.__getitem__)
            assert row["chosen"] == chosen
            equal(real[k], row["own_plan_return"])
            equal(real[chosen], row["selected_return"])
            equal(max(real) - real[chosen], row["regret"])
            correct = sum((scores[i] - scores[j]) * (real[i] - real[j]) > 0 for i, j in good_pairs)
            assert len(good_pairs) == row["valid_pairs"] and correct == row["correct_pairs"]
            if good_pairs:
                equal(correct / len(good_pairs), row["accuracy"])
            else:
                assert row["accuracy"] is None
            if name not in ("full", "ada-retained"):
                equal(row["reward_mse"], item["methods"]["frozen"]["reward_mse"])
    for m in models:
        trials = [s["methods"][m] for s in states]
        eligible = [r["accuracy"] for r in trials if r["accuracy"] is not None]
        rows.append(
            dict(
                task=cfg["task"],
                shift=cfg["shift"],
                seed=cfg["seed"],
                training_episodes=cfg["trained_episodes"],
                samples=cfg["samples"],
                iterations=cfg["iterations"],
                model=m,
                n_states=len(states),
                states_with_pairs=len(eligible),
                accuracy=mean(eligible) if eligible else None,
                regret=mean(r["regret"] for r in trials),
                own=mean(r["own_plan_return"] for r in trials),
                chosen=mean(r["selected_return"] for r in trials),
                best=mean(x["best"] for x in states),
                head_mse=mean(r["reward_mse"] for r in trials),
            )
        )
    return rows


def main(args):
    rows = []
    for f in sorted(args.root.glob("*/*/run*/ranking.json")):
        rows.extend(audit(f))
    if not rows:
        return
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        "Complete groups",
        len(rows) // 7,
        "states",
        sum(r["n_states"] for r in rows if r["model"] == "frozen"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args())
