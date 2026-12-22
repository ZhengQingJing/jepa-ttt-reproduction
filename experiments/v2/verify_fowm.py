"""Compare the batched FOWM planner and the official one at batch size one."""

from pathlib import Path
import argparse
import torch
import numpy as np
from fowm_offline import configure, make_agent
from fowm_plan import BatchedFOWM
from tasks import write_json


def main(args):
    configure(5)
    src = torch.load(args.base, map_location="cpu", weights_only=True)
    task = src["task"]
    agent = make_agent(args.fowm, 15 if task == "cube" else 10, 64)
    agent.model.load_state_dict(src["weights"]["model"])
    agent.model_target.load_state_dict(src["weights"]["model_target"])
    frames = np.load(args.data / task / "frames.npy", mmap_mode="r")
    results = []
    for graph in (False, True):
        plan = BatchedFOWM(agent, graph)
        for training in (False, True):
            configure(117)
            ref = [
                agent.act(frames[i], i == 0, not training, src["step"]).numpy() for i in range(4)
            ]
            configure(117)
            obs = [plan.act(np.array(frames[i : i + 1]), i == 0, training)[0] for i in range(4)]
            deltas = np.max(np.abs(np.stack(ref) - np.stack(obs)), axis=1)
            assert deltas.max() < 1e-5, deltas
            results.append(dict(graph=graph, training=training, max_abs_by_step=deltas.tolist()))
    write_json(args.output, dict(task=task, model_sha=src["model_sha"], results=results))
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fowm", "base", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    main(p.parse_args())
