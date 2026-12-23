"""Check each discounted sum and attribute the forecast gap on paired starts."""

from pathlib import Path
from argparse import ArgumentParser
import json
import csv
import numpy as np

METHODS = ("frozen", "dense-replay", "action-only", "correction", "repeat-500")


def multirun(folder, method, n):
    frames = []
    aggregate = []
    for seed in [0] if method in ("frozen", "repeat-500") else [0, 1, 2]:
        path = folder / method / f"run{seed}.json"
        if not path.exists():
            return None, None
        d = json.loads(path.read_text())
        if len(d["rows"]) < n:
            return None, None
        assert d["task"] == "cube" and d["shift"] == "quadratic" and d["method"] == method
        assert d["run"] == seed and len(d["rows"]) <= 100
        # If the paired runs are present, bind each probe to its matching checkpoint.
        root = folder.parent / "paired/cube/quadratic"
        if (root / "frozen.json").is_file():
            frozen = json.loads((root / "frozen.json").read_text())["spec"]["hashes"]
            for k in ["encoder", "projector", "reward"]:
                assert frozen[k] == d["parameters"][k]
            if method == "frozen":
                assert frozen == d["parameters"]
            elif method == "repeat-500":
                assert frozen != d["parameters"] and set(frozen) == set(d["parameters"])
            else:
                weights = json.loads((root / method / f"run{seed}/result.json").read_text())
                assert (
                    weights["complete"]
                    and weights["final"] == d["parameters"]
                    and weights["episode"] == 16
                )
        for samples, iterations in [(32, 3), (256, 6)]:
            target = (
                folder.parent
                / "search-budget/cube/quadratic"
                / f"run{seed}"
                / method
                / f"n{samples}-i{iterations}.json"
            )
            if target.is_file():
                assert json.loads(target.read_text())["parameters"] == d["parameters"]
        assert d["budgets"] == {"small": [32, 4, 3], "large": [256, 32, 6]}
        records = []
        frames.append([r["frame"] for r in d["rows"][:n]])
        assert frames[0] == frames[-1]
        for i, r in enumerate(d["rows"][:n]):
            assert r["seed"] == 1000000 + i and len(r["frame"]) == 64
            by_budget = []
            for label in ("small", "large"):
                record = r["budgets"][label]
                actions = np.asarray(record["actions"])
                assert actions.shape == (5, 15) and np.max(np.abs(actions)) <= 1.000001
                assert 1 <= record["executed_steps"] <= 25
                mse = np.asarray(record["mse"])
                assert mse.shape == (5,) and np.isfinite(mse).all() and mse.min() >= 0
                values = []
                for key in ("prediction", "realized", "observed_head"):
                    vector = np.asarray(record[key])
                    assert vector.shape == (5,) and 0 <= vector.min() <= vector.max() <= 1.00001
                    total = float(vector @ np.power(0.99, np.arange(1, 6)))
                    assert abs(total - record[key + "_return"]) < 1e-7
                    if key != "prediction":
                        last = (record["executed_steps"] - 1) // 5
                        np.testing.assert_allclose(vector[last:], vector[last], atol=1.0e-6, rtol=0)
                    values.append(total)
                pred, real, head = values
                by_budget.append(
                    [
                        pred,
                        real,
                        head,
                        pred - real,
                        pred - head,
                        head - real,
                        float(np.mean(record["mse"])),
                        int(record["executed_steps"] < 25),
                    ]
                )
            records.append(by_budget)
        aggregate.append(records)
    return np.asarray(aggregate), frames[0]


def main(args):
    rows = []
    for split, a, b in [("initial", 0, 8), ("additional", 8, 100), ("all", 0, 100)]:
        shared = None
        for m in METHODS:
            block, frames = multirun(args.inputs, m, b)
            if block is None:
                continue
            if shared is None:
                shared = frames
            assert shared == frames
            data = block[:, a:b]
            both_full = np.all(data[:, :, :, 7] == 0, axis=2)
            out = dict(
                method=m,
                split=split,
                starts=b - a,
                models=len(block),
                both_25=int(both_full.sum()),
            )
            metrics = [
                "predicted",
                "observed",
                "head",
                "optimism",
                "prediction_gap",
                "head_gap",
                "latent_mse",
                "early_stop",
            ]
            for idx, k in enumerate(metrics):
                x = data[:, :, :, idx].mean(axis=0)
                change = x[:, 1] - x[:, 0]
                out[k + "_small"] = x[:, 0].mean()
                out[k + "_large"] = x[:, 1].mean()
                out[k + "_delta"] = change.mean()
                if idx in (0, 1, 3):
                    rg = np.random.default_rng(23314)
                    ci = np.quantile(
                        rg.choice(change, (10000, len(x))).mean(axis=1), [0.025, 0.975]
                    )
                    out[k + "_lo"] = ci[0]
                    out[k + "_hi"] = ci[1]
                if idx == 3:
                    diff = data[:, :, 1, idx] - data[:, :, 0, idx]
                    out["optimism_delta_both_25"] = (
                        float(diff[both_full].mean()) if both_full.any() else None
                    )
            assert (
                abs(out["optimism_delta"] - out["prediction_gap_delta"] - out["head_gap_delta"])
                < 1.0e-7
            )
            rows.append(out)
            print(
                m,
                split,
                *(round(out[x + "_delta"], 5) for x in ("predicted", "observed", "optimism")),
            )
    if rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
