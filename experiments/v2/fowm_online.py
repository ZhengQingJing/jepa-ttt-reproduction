"""Run the official FOWM learner with the JEPA-TTT interaction budget.

Online and offline sampling are balanced. Only simulator scores are used
for learning. The simple reference path calls upstream TDMPC.act directly.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import numpy as np
import torch
import time
import cv2
from tasks import Task, SHIFTS, evaluate_rows, write_json
from fowm_offline import (
    BlockReplay,
    make_agent,
    configure,
    fingerprint,
    rng_state,
    restore_rng,
    atomic,
    agent_state,
    restore,
)

cv2.setNumThreads(0)


def image(env):
    return (
        cv2.resize(env.render(), (84, 84), interpolation=cv2.INTER_AREA).transpose(2, 0, 1).copy()
    )


class OnlineBuffer(BlockReplay):
    """Append full, equal-length episodes to a separate prioritized buffer."""

    def __init__(self, cfg, episodes, horizon):
        self.length = horizon // 5
        cap = episodes * self.length
        shape = (cap + episodes, 3, 84, 84)
        super().__init__(
            cfg,
            np.empty(shape, np.uint8),
            np.zeros((cap, cfg.action_dim), np.float32),
            np.zeros(cap, np.float32),
            np.arange(episodes + 1) * self.length,
        )
        self.max_size = 0
        self.offline = False

    def append(self, pixels, actions, rewards):
        t = self.max_size
        n = self.length
        assert len(pixels) == n + 1 and len(actions) == len(rewards) == n
        off = t + t // n
        self.frames[off : off + n + 1].copy_(torch.from_numpy(np.stack(pixels)))
        self.actions[t : t + n].copy_(torch.as_tensor(np.stack(actions)))
        self.reward[t : t + n].copy_(torch.tensor(rewards))
        self.priorities[t : t + n] = max(self.priorities[:t], default=1.0)
        self.max_size += n

    def state(self):
        n = self.max_size
        return dict(
            n=n,
            frames=self.frames[: n + n // self.length].clone(),
            actions=self.actions[:n].cpu(),
            reward=self.reward[:n].cpu(),
            priorities=self.priorities[:n].copy(),
        )

    def reload(self, state):
        n = state["n"]
        self.frames[: n + n // self.length].copy_(state["frames"])
        self.actions[:n].copy_(state["actions"])
        self.reward[:n].copy_(state["reward"])
        self.priorities[:n] = state["priorities"]
        self.max_size = n


def interact(task, agent, shift, seeds, updates, training=False, buffer=None, fast=None):
    """One deployment episode or an independent batch of held-out starts."""
    if training or fast is None:
        assert len(seeds) == 1
    with ExitStack() as scope:
        envs = []
        for seed in seeds:
            env = task.env(seed, shift)
            scope.callback(env.close)
            envs.append(env)
        pixels = [np.stack([image(e) for e in envs])]
        values = [[] for _ in seeds]
        hits = [[] for _ in seeds]
        done = [False] * len(seeds)
        if training:
            blocks = []
            rewards = []
        for block in range(task.horizon // 5):
            if fast is not None:
                acts = fast.act(pixels[-1], block == 0, training)
            else:
                acts = agent.act(
                    pixels[-1][0], t0=block == 0, eval_mode=not training, step=updates
                ).numpy()[None]
            for n, env in enumerate(envs):
                if done[n]:
                    continue
                for cmd in acts[n].reshape(5, task.dim):
                    reward, hit = env.step(cmd)
                    values[n].append(reward)
                    hits[n].append(hit)
                    if hit and not training:
                        done[n] = True
                        break
            if all(done):
                break
            if training:
                blocks.append(acts[0].copy())
                rewards.append(values[0][-1])
            pixels.append(np.stack([image(e) for e in envs]))
        if training:
            buffer.append([v[0] for v in pixels], blocks, rewards)
        return [task.result(s, v, h) for s, v, h in zip(seeds, values, hits)]


def evaluate(task, agent, shift, n, updates, fast, chunk):
    # The official evaluation has stochastic elite draws. Fix the stream
    # across evaluations and leave the training RNG exactly as it was.
    snapshot = rng_state()
    prior = getattr(agent, "_prev_mean", None)
    rows = []
    try:
        np.random.seed(20777)
        torch.manual_seed(20777)
        for first in range(0, n, chunk):
            seeds = [1000000 + i for i in range(first, min(n, first + chunk))]
            rows.extend(interact(task, agent, shift, seeds, updates, fast=fast))
    finally:
        restore_rng(snapshot)
        if prior is not None:
            agent._prev_mean = prior
    return evaluate_rows(rows)


def run(args, task, shift, seed):
    config = {
        k: v
        for k, v in vars(args).items()
        if k not in ("base", "data", "fowm", "out", "shifts", "seeds")
    }
    config.update(shift=shift, seed=seed, mode="fowm")
    base = torch.load(args.base, map_location="cpu", weights_only=True)
    assert base["task"] == args.task
    config.update(
        source_steps=base["step"],
        source_sha=base["model_sha"],
        keep_adam="optim" in base and "pi_optim" in base,
    )
    root = args.out / task.key / shift / "fowm" / f"run{seed}"
    root.mkdir(parents=True, exist_ok=True)
    summary = root / "result.json"
    path = root / "resume.pt"
    if summary.exists():
        old = json.loads(summary.read_text())
        assert old["config"] == config
        if old["complete"]:
            return
    configure(110000 + seed)
    agent = make_agent(args.fowm, task.dim * 5, 64)
    cfg = agent.cfg
    cfg.iterations = args.iterations
    cfg.num_samples = args.samples
    cfg.num_elites = args.elites
    agent.model.load_state_dict(base["weights"]["model"])
    agent.model_target.load_state_dict(base["weights"]["model_target"])
    assert fingerprint(agent.model) == base["model_sha"]
    if config["keep_adam"]:
        agent.optim.load_state_dict(base["optim"])
        agent.pi_optim.load_state_dict(base["pi_optim"])
    offline = BlockReplay.load(cfg, args.data / task.key)
    offline.priorities[:] = base["priorities"]
    online = OnlineBuffer(cfg, args.episodes, task.horizon)
    del base
    fast = None
    if args.fast:
        from fowm_plan import BatchedFOWM

        fast = BatchedFOWM(agent)
    else:
        assert args.chunk == 1

    def digests():
        return {k: fingerprint(v) for k, v in agent.model.named_children()}

    result = dict(
        config=config,
        complete=False,
        updates=0,
        initial=digests(),
        online=[],
        checkpoints=[],
        losses=[],
    )
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["result"]["config"] == config
        restore(agent, ck)
        result = ck["result"]
        online.reload(ck["online"])
        offline.priorities[:] = ck["offline"]
        del ck

    def measure(ep):
        before = digests()
        scores = evaluate(task, agent, shift, args.eval_n, result["updates"], fast, args.chunk)
        assert before == digests()
        result["checkpoints"].append(dict(episode=ep, updates=result["updates"], eval=scores))
        result.update(
            final=before,
            complete=ep == args.episodes,
            episode=ep,
            changed=sorted(k for k in before if result["initial"][k] != before[k]),
        )
        if ep == args.episodes:
            assert result["updates"] == ep * (task.horizon - 18) // 64
            if result["updates"]:
                assert set(result["changed"]) == set(before)
            atomic(root / "weights.pt", agent.state_dict())
        write_json(summary, result)
        print(
            "FOWM EVAL",
            task.key,
            shift,
            seed,
            ep,
            result["updates"],
            scores["mean"],
            scores["success_rate"],
            flush=True,
        )

    if not result["checkpoints"]:
        measure(0)
    start = len(result["online"])
    clock = time.monotonic()
    for i in range(start, args.episodes):
        row = interact(
            task,
            agent,
            shift,
            [4000000 + seed * 100000 + i + 1],
            result["updates"],
            training=True,
            buffer=online,
            fast=fast,
        )[0]
        result["online"].append(row)
        ep = i + 1
        while result["updates"] < ep * (task.horizon - 18) // 64:
            met = agent.update(
                online, config["source_steps"] + result["updates"], demo_buffer=offline
            )
            assert met["demo_batch_size"] == 32 and np.isfinite(met["total_loss"])
            result["losses"].append([met["total_loss"], met["pi_loss"]])
            result["updates"] += 1
        if i == start or ep % 10 == 0:
            print(
                "progress",
                ep,
                result["updates"],
                "s/ep",
                round((time.monotonic() - clock) / (ep - start), 3),
                flush=True,
            )
        if ep % args.period == 0 or ep == args.episodes:
            measure(ep)
            if ep < args.episodes:
                atomic(
                    path,
                    dict(
                        result=result,
                        online=online.state(),
                        offline=offline.priorities,
                        **agent_state(agent),
                    ),
                )
    if path.exists() and result["complete"]:
        path.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=SHIFTS)
    for k in ("base", "data", "fowm", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--shifts", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--period", type=int, default=50)
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--chunk", type=int, default=1)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--elites", type=int, default=32)
    p.add_argument("--fast", action="store_true")
    args = p.parse_args()
    task = Task(args.task)
    for shift in args.shifts or SHIFTS[args.task]:
        for seed in args.seeds:
            run(args, task, shift, seed)
