"""One-step, five-block and no-motion controls on archived diagnostic traces."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from tasks import SHIFTS, ROOT, write_json


def diagnostic(d, comparison):
    z = d["z"].float().numpy().astype(np.float64)
    n, t, f = z.shape
    assert n == 100 and f == 192 and t in (51, 301)
    # Same context endpoints as src/experiment.py::diagnostic. Take a
    # separate difference at every forecast horizon, then average over
    # all windows within a trajectory before resampling trajectories.
    start = np.arange(t - 35)
    delta = np.stack(
        [np.mean((z[:, start + 10] - z[:, start + 15 + 5 * k]) ** 2, axis=-1) for k in range(5)],
        axis=-1,
    )
    nochange = delta == 0
    per = delta.mean((1, 2))
    rng = np.random.default_rng(481901)
    boot = per[rng.integers(0, n, (10000, n))].mean(1)
    return dict(
        trajectories=n,
        windows_per_trajectory=int(len(start)),
        comparisons=delta.size,
        exact_ties=int(nochange.sum()),
        unchanged_fraction=float(nochange.mean()),
        all_five_unchanged=float(nochange.all(-1).mean()),
        copy_last_mse=float(per.mean()),
        by_horizon=delta.mean((0, 1)).tolist(),
        copy_last_ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        second_half_mse=float(delta[:, len(start) // 2 :].mean()),
        frozen_mse=comparison["frozen_mse"],
        adapted_mse=comparison["final_mse"]["mean"],
        trajectory_means=per.tolist(),
    )


def main(args):
    rows = {}
    for task, shifts in SHIFTS.items():
        for shift in shifts:
            sub = Path(task) / shift
            file = args.archive / sub / "diagnostic.pt"
            if task == "two":
                base = ROOT / "results" / ("two-room-" + shift)
            else:
                base = ROOT / "results" / "additional" / sub
            c = json.loads((base / "comparison.json").read_text())
            d = torch.load(file, map_location="cpu", weights_only=True)
            r = diagnostic(d, c)
            rows[str(sub)] = r
            print(sub, r["copy_last_mse"], r["unchanged_fraction"], r["adapted_mse"])
    write_json(args.output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    main(p.parse_args())
