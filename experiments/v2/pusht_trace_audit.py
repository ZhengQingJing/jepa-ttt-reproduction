"""Replay the exact PushT commands saved during fixed-trajectory diagnostics."""

from pathlib import Path
import argparse
import numpy as np
import torch
from tasks import Task, write_json
from pusht_dynamics import replay


def main(args):
    task = Task("pusht")
    d = torch.load(
        args.archive / "action" / "diagnostic.pt", map_location="cpu", weights_only=True
    )
    z = d["z"].numpy()
    commands = d["a"].cpu().numpy()
    data = {}
    for i, cmd in enumerate(commands):
        seed = 2000000 + i
        row, params, _, s = replay(task, seed, "action", cmd)
        bounded, _, _, sb = replay(task, seed, "bounded", cmd)
        # An exact constant suffix can include natural inactivity. Report it
        # independently from simulator visibility and block displacement.
        changed = (z[i, 1:] != z[i, :-1]).any(axis=1)
        last = np.flatnonzero(changed)
        data[str(seed)] = dict(
            action=row,
            bounded=bounded,
            final_latent_change_step=int(last[-1] + 1) if len(last) else 0,
        )
        if i in (0, 1, 2):
            np.savez_compressed(
                args.output.parent / f"diagnostic-{seed}.npz", action=s, bounded=sb, commands=cmd
            )
        if i % 20 == 0:
            print(i, row["last_visible"], flush=True)
    summary = {}
    for key in ["action", "bounded"]:
        entries = [v[key] for v in data.values()]
        summary[key] = dict(
            traces=len(entries),
            lost_by_50=sum(r["last_visible"] <= 50 for r in entries),
            last_visible_median=float(np.median([r["last_visible"] for r in entries])),
            peak_mean=float(np.mean([r["peak"] for r in entries])),
            total_late_motion_steps=sum(r["late_moves"] for r in entries),
        )
    summary["latents_constant_after_50"] = sum(
        r["final_latent_change_step"] <= 50 for r in data.values()
    )
    write_json(args.output, dict(physical_parameters=params, summary=summary, rows=data))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    parsed = p.parse_args()
    parsed.output.parent.mkdir(parents=True, exist_ok=True)
    main(parsed)
