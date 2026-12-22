"""Adapt the official FOWM pixel agent to the four JEPA-TTT tasks.

Use the pinned upstream learner and actor. This adapter implements the new
transition layout, priority indexing, and resumable offline training only.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import numpy as np
import torch
import yaml

VERSION = "bf7985876eb4baa827f41567cb6fb47b5da93ed4"


def make_agent(root, dim, batch):
    sys.path.insert(0, str(Path(root).resolve() / "src"))
    from algorithm.tdmpc import TDMPC

    params = {}
    for f in ("config", "pixels"):
        params.update(yaml.safe_load((Path(root) / "cfgs" / (f + ".yaml")).read_text()))
    params.update(
        modality="pixels",
        action_dim=dim,
        batch_size=batch,
        discount=0.99,
        uncertainty_cost=1.0,
        expectile=0.9,
        num_samples=256,
        iterations=6,
        num_elites=32,
        mixture_coef=0.1,
        lr=0.0003,
        horizon=5,
        horizon_schedule=5,
        demo_schedule=0.5,
        std_schedule=0.05,
        use_wandb=False,
    )
    cfg = SimpleNamespace(**params)
    agent = TDMPC(cfg)
    return agent


def configure(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def rng_state():
    return (np.random.get_state(), torch.random.get_rng_state(), torch.cuda.get_rng_state())


def restore_rng(state):
    np.random.set_state(state[0])
    torch.random.set_rng_state(state[1].cpu())
    torch.cuda.set_rng_state(state[2].cpu())


def atomic(path, state):
    tmp = path.with_suffix(".part")
    torch.save(state, tmp)
    tmp.replace(path)


def agent_state(agent):
    return dict(
        weights=agent.state_dict(),
        optim=agent.optim.state_dict(),
        pi_optim=agent.pi_optim.state_dict(),
        random=rng_state(),
    )


def restore(agent, ck):
    agent.model.load_state_dict(ck["weights"]["model"])
    agent.model_target.load_state_dict(ck["weights"]["model_target"])
    agent.optim.load_state_dict(ck["optim"])
    agent.pi_optim.load_state_dict(ck["pi_optim"])
    restore_rng(ck["random"])


def fingerprint(model):
    h = hashlib.sha256()
    for n, x in model.state_dict().items():
        h.update(n.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class BlockReplay:
    """PER on the recorded episodes. Clip the suffix at its own episode boundary.

    The upstream dynamics and TD losses stop at done. Padding repeats the
    last in-episode transition (also for the unmasked upstream actor loss).
    The finite time budget is a truncation, so bootstrap through it.
    """

    def __init__(self, cfg, frames, actions, rewards, offsets):
        from algorithm.helper import aug
        from copy import copy

        self.cfg = copy(cfg)
        self.aug = aug(cfg)
        self.frames = torch.as_tensor(frames, device="cpu")
        self.actions = torch.as_tensor(actions, device="cuda", dtype=torch.float32)
        self.reward = torch.as_tensor(rewards, device="cuda", dtype=torch.float32)
        lengths = np.diff(offsets)
        assert (lengths > 0).all() and offsets[0] == 0 and offsets[-1] == len(actions)
        assert frames.shape == (len(actions) + len(lengths), 3, 84, 84)
        self.episode = np.repeat(np.arange(len(lengths)), lengths)
        self.last = np.repeat(np.asarray(offsets[1:]) - 1, lengths)
        self.priorities = np.ones(len(actions), np.float64)
        self.max_size = len(actions)
        self.offline = True

    @classmethod
    def load(cls, cfg, folder):
        a = np.load(folder / "transitions.npz")
        x = np.load(folder / "frames.npy", mmap_mode="c")
        return cls(cfg, x, a["action"], a["reward"], a["offsets"])

    def update_priorities(self, idx, p):
        self.priorities[np.asarray(idx)] = p.detach().flatten().cpu().numpy() + 1e-6

    def sample(self):
        n = self.max_size
        p = self.priorities[:n] ** self.cfg.per_alpha
        p /= p.sum()
        batch = self.cfg.batch_size
        idx = np.random.choice(n, batch, p=p, replace=not self.offline or n < batch)
        w = (n * p[idx]) ** (-self.cfg.per_beta)
        weights = torch.as_tensor(w / w.max(), device="cuda", dtype=torch.float32)
        sequence = np.minimum(
            idx[None] + np.arange(self.cfg.horizon)[:, None], self.last[idx][None]
        )
        frame_idx = np.concatenate([idx[None], sequence + 1]) + self.episode[idx]
        # Pack all six views for one transfer. The augmenter chooses independent
        # shifts per image, as in the official single-view implementation.
        pics = self.frames[torch.from_numpy(frame_idx)].flatten(0, 1).cuda().float()
        pics = self.aug(pics).reshape(self.cfg.horizon + 1, batch, 3, 84, 84)
        ix = torch.as_tensor(sequence, device="cuda")
        done = torch.as_tensor(sequence == self.last[idx][None], device="cuda").unsqueeze(-1)
        reward = self.reward[ix].unsqueeze(-1)
        return (
            pics[0],
            pics[1:],
            self.actions[ix],
            reward,
            torch.ones_like(reward),
            done,
            torch.from_numpy(idx),
            weights,
        )


def pretrain(args):
    configure(args.seed)
    dest = args.output / args.task
    dest.mkdir(parents=True, exist_ok=True)
    data = args.data / args.task
    description = json.loads((data / "complete.json").read_text())
    agent = make_agent(args.fowm, 15 if args.task == "cube" else 10, args.batch)
    buffer = BlockReplay.load(agent.cfg, data)
    initial = fingerprint(agent.model)
    assert description["task"] == args.task
    start = 0
    path = dest / "latest.pt"
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert (ck["seed"], ck["batch"], ck["task"]) == (args.seed, args.batch, args.task)
        restore(agent, ck)
        buffer.priorities[:] = ck["priorities"]
        start = ck["step"]
        del ck
    t = time.monotonic()
    print("offline", args.task, description, "starting", start, flush=True)
    for i in range(start, args.updates):
        metrics = agent.update(buffer, i)
        k = i + 1
        if k in (1, 10, 50, 100) or k % 250 == 0 or k == args.updates:
            values = {
                key: float(metrics[key])
                for key in (
                    "total_loss",
                    "consistency_loss",
                    "reward_loss",
                    "Q_value_loss",
                    "V_value_loss",
                    "pi_loss",
                    "grad_norm",
                )
            }
            assert np.isfinite(list(values.values())).all(), values
            event = dict(
                step=k,
                seconds_per_update=(time.monotonic() - t) / (k - start),
                max_mb=torch.cuda.max_memory_allocated() // 2**20,
                **values,
            )
            print(json.dumps(event), flush=True)
            with (dest / "training.jsonl").open("a") as fp:
                fp.write(json.dumps(event) + "\n")
        if k in (100, 500) or k % 1000 == 0 or k == args.updates:
            sha = fingerprint(agent.model)
            assert sha != initial
            log = dict(
                task=args.task,
                seed=args.seed,
                step=k,
                batch=args.batch,
                source=description,
                initial_sha=initial,
                model_sha=sha,
                fowm_revision=VERSION,
            )
            atomic(path, dict(**log, priorities=buffer.priorities, **agent_state(agent)))
            if k in [100, 500, 1000, 2500, 5000, 10000, 15000, 20000, 25000, args.updates]:
                # Transfer model and Adam moments for uninterrupted fine tuning.
                atomic(
                    dest / f"offline-{k}.pt",
                    dict(
                        **log,
                        weights=agent.state_dict(),
                        optim=agent.optim.state_dict(),
                        pi_optim=agent.pi_optim.state_dict(),
                        priorities=torch.from_numpy(buffer.priorities.copy()),
                    ),
                )
            (dest / "progress.json").write_text(json.dumps(log, indent=2) + "\n")
    print("done", args.task, args.updates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["two", "reacher", "cube", "pusht"])
    parser.add_argument("--fowm", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=25000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3072)
    pretrain(parser.parse_args())
