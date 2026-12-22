"""Trace the frozen CEM controller, not just the open-loop pushing policy."""

from pathlib import Path
import json
import argparse
import numpy as np
import torch
from tasks import Task, write_json
from run_jepa import evaluate
from cem import CEM
from experiment import digest


class Instrumented(Task):
    def __init__(self, bounded):
        super().__init__("pusht")
        self.bounded = bounded
        self.trace = {}

    def env(self, seed, shift):
        env = super().env(seed, shift)
        if self.bounded:
            target = env.target
            env.target = lambda a: np.clip(target(a), 0.0, float(env.base.window_size))
        step = env.step
        r = self.trace[seed] = dict(commands=[], xy=[], coverage=[], angles=[], pos=[], target=[])

        def trace(a):
            r["target"].append(np.asarray(env.target(a)).tolist())
            value, hit = step(a)
            x = env.state()
            r["xy"].append(x[:2].tolist())
            r["pos"].append(x[2:4].tolist())
            r["coverage"].append(value)
            r["commands"].append(a.tolist())
            r["angles"].append(float(x[4]))
            return value, hit

        env.step = trace
        r["radius"] = next(iter(env.base.agent.shapes)).radius
        return env


def summarize(trace):
    xy = np.asarray(trace["xy"])
    radius = trace["radius"]
    visible = ~np.any((xy < -radius) | (xy > 512 + radius), axis=-1)
    block = np.asarray(trace["pos"])
    return dict(
        last_visible=int(np.nonzero(visible)[0][-1] + 1) if visible.any() else 0,
        late_visibility=float(visible[50:].mean()) if len(xy) > 50 else None,
        distance_max=float(np.linalg.norm(xy - 256, axis=1).max()),
        late_displacement=float(np.linalg.norm(np.diff(block[49:], axis=0), axis=1).sum()),
        peak=float(np.max(trace["coverage"])),
    )


def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    archive = json.loads(args.archive.read_text())
    refs = archive["evaluations"]["action"]["episodes"]
    for bounded in [False, True]:
        task = Instrumented(bounded)
        p = task.planner()
        assert (
            digest(p.model, {"action_encoder", "predictor", "pred_proj"})
            == archive["settings"]["initial_predictor_sha"]
        )
        assert digest(p.model, {"encoder", "projector"}) == archive["settings"]["encoder_sha"]
        assert digest(p.head, {"head"}) == archive["settings"]["reward_sha"]
        cem = CEM(p)
        name = "bounded" if bounded else "action"
        out = {}
        for start in range(0, args.count, 4):
            rows = evaluate(task, cem, "action", 4, 4, 1000000 + start)["episodes"]
            for i, row in enumerate(rows):
                ref = refs[i + start]
                assert ref["seed"] == row["seed"]
                delta = row["score"] - ref["score"]
                result = summarize(task.trace[row["seed"]])
                print(name, row["seed"], "delta", delta, result, flush=True)
                out[str(row["seed"])] = dict(
                    row=row, delta=delta, summary=result, trace=task.trace[row["seed"]]
                )
            write_json(args.output / (name + ".json"), out)
        del cem, p
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--count", default=8, type=int)
    args = p.parse_args()
    assert args.count % 4 == 0 and 4 <= args.count <= 100
    main(args)
