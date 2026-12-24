"""Audit fixed-weight planner-budget tests and compute paired uncertainty over starts."""

import argparse
from pathlib import Path
import json, csv
from statistics import stdev
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = (("cube", "quadratic"), ("two", "grid"))
MODES = ("frozen", "dense-replay", "action-only", "correction")
BUDGETS = ((32, 3), (256, 6), (32, 6), (256, 3))


def load(p):
    return json.loads(p.read_text())


def validate(folder, task, shift, mode, seed):
    base = folder / "search-budget" / task / shift / f"run{seed}" / mode
    files = [base / f"n{n}-i{it}.json" for n, it in BUDGETS]
    if not all(p.is_file() for p in files):
        return {}
    paired = folder / "paired" / task / shift
    if mode == "frozen":
        data = load(paired / "frozen.json")
        target = data["eval"]["episodes"]
        hashes = data["spec"]["hashes"]
    elif mode in ("repeat-500", "archive-500"):
        source = load(paired / "frozen.json")["spec"]["hashes"]
        hashes = load(files[0])["parameters"]
        for k in ("encoder", "projector", "reward"):
            assert hashes[k] == source[k]
        assert set(hashes) == set(source) and hashes != source
        if task == "cube":
            assert hashes == load(folder / "search-open" / mode / "run0.json")["parameters"]
        else:
            data = load(ROOT / f"results/two-room-grid/run{seed}/ttt.json")
            assert data["checkpoints"][-1]["episode"] == 500
            full_scores = data["checkpoints"][-1]["eval"]["episodes"]["end_score"]
    else:
        data = load(paired / mode / f"run{seed}" / "result.json")
        assert data["complete"] and data["episode"] == 16
        hashes = data["final"]
        target = data["checkpoints"][-1]["eval"]["episodes"]
    out = {}
    for (n, it), path in zip(BUDGETS, files):
        d = load(path)
        assert d["parameters"] == hashes
        expected_episodes = (
            0 if mode == "frozen" else (500 if mode in ("repeat-500", "archive-500") else 16)
        )
        assert d["training_episodes"] == expected_episodes
        assert (d["seed"], d["task"], d["shift"], d["method"]) == (seed, task, shift, mode)
        assert (d["samples"], d["iterations"], d["elites"], d["horizon"]) == (n, it, n // 8, 5)
        rows = d["episodes"]
        if len(rows) < 8:
            return {}
        assert len(rows) <= 100 and [r["seed"] for r in rows] == list(
            range(1000000, 1000000 + len(rows))
        )
        for row in rows:
            assert 1 <= row["steps"] <= 50 and 0 <= row["score"] <= 1.000001
            assert row["score"] == row["terminal_score"]
        scores = np.array([r["score"] for r in rows])
        if mode == "archive-500" and (n, it) == (256, 6):
            np.testing.assert_allclose(scores, full_scores[: len(rows)], rtol=0, atol=1e-7)
        if (n, it) == (32, 3) and mode in MODES:
            np.testing.assert_allclose(scores[:8], [r["score"] for r in target], rtol=0, atol=1e-7)
        if (n, it) == (256, 6) and mode == "frozen":
            if task == "two":
                ref = load(ROOT / "results/two-room-grid/frozen/frozen.json")["grid"]["episodes"][
                    "end_score"
                ]
            else:
                x = load(ROOT / "results/additional/cube/quadratic/frozen.json")
                ref = [r["score"] for r in x["evaluations"]["quadratic"]["episodes"]]
            np.testing.assert_allclose(scores, ref[: len(rows)], rtol=0, atol=1e-7)
        out[n, it] = (scores, np.array([float(r["success"]) for r in rows]))
    return out


def main(args):
    final = []
    for task, shift in TASKS:
        baseline = {}
        for mode in (*MODES, "repeat-500" if task == "cube" else "archive-500"):
            seeds = [0] if mode in ("frozen", "repeat-500") else [0, 1, 2]
            runs = [validate(args.inputs, task, shift, mode, s) for s in seeds]
            if not all(runs):
                continue
            for split, start, stop in (("initial", 0, 8), ("additional", 8, 100), ("all", 0, 100)):
                if not all(len(r[k][0]) >= stop for r in runs for k in BUDGETS[:2]):
                    continue
                row = dict(
                    task=task,
                    shift=shift,
                    method=mode,
                    n_models=len(runs),
                    split=split,
                    n_starts=stop - start,
                )
                for metric, j in (("score", 0), ("hit", 1)):

                    def matrix(key, j=j, start=start, stop=stop, runs=runs):
                        return np.stack([r[key][j][start:stop] for r in runs])

                    for key in BUDGETS if stop == 8 else BUDGETS[:2]:
                        x = matrix(key)
                        row[f"{metric}_{key[0]}_{key[1]}"] = float(x.mean())
                    lower, upper = map(matrix, BUDGETS[:2])
                    delta = (upper - lower).mean(0)
                    # Change in the advantage over frozen, keeping the four
                    # measurements of each start paired in every bootstrap draw.
                    if mode == "frozen":
                        baseline[split, metric] = delta
                    for key in ("value", "lo", "hi"):
                        row[metric + "_interaction_" + key] = None
                    if mode != "frozen" and (split, metric) in baseline:
                        interaction = delta - baseline[split, metric]
                        rng_i = np.random.default_rng(61223 + stop)
                        boot_i = rng_i.choice(interaction, (10000, len(delta)), replace=True).mean(
                            1
                        )
                        row[metric + "_interaction_value"] = float(interaction.mean())
                        row[metric + "_interaction_lo"] = float(np.quantile(boot_i, 0.025))
                        row[metric + "_interaction_hi"] = float(np.quantile(boot_i, 0.975))
                    changes = (upper - lower).mean(1)
                    rng = np.random.default_rng(23918 + stop)
                    boot = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
                    row.update(
                        {
                            metric + "_change": float(delta.mean()),
                            metric + "_change_sd": stdev(changes.tolist())
                            if len(runs) > 1
                            else None,
                            metric + "_positive": int((delta > 1.0e-6).sum()),
                            metric + "_negative": int((delta < -1.0e-6).sum()),
                            metric + "_lo": float(np.quantile(boot, 0.025)),
                            metric + "_hi": float(np.quantile(boot, 0.975)),
                        }
                    )
                final.append(row)
    if not final:
        return
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(final[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(final)
    print("Checked", len(final), "completed search-budget comparisons")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args())
