"""CNN PPO pretraining and persistent PPO-TTT (JEPA-TTT v2, §9).

No privileged simulator state enters the policy. Training uses the same
oracle score function that defines the task. Deterministic evaluation has a
separate seed suite and never writes to the training rollout buffer.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import multiprocessing as mp
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from torch import nn
from tasks import Task, SHIFTS, evaluate_rows, write_json

cv2.setNumThreads(0)


class ActorCritic(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 8, 4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
        )
        self.actor = nn.Linear(256, dim)
        self.critic = nn.Linear(256, 1)
        self.logstd = nn.Parameter(torch.zeros(dim))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(
                    m.weight,
                    gain=0.01 if m is self.actor else 1.0 if m is self.critic else math.sqrt(2),
                )
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.layers(x.float().permute(0, 3, 1, 2) / 255.0)
        return self.actor(h), self.logstd.expand(len(x), -1), self.critic(h).squeeze(-1)


def logprob(a, mu, ls):
    return (-0.5 * ((a - mu) * torch.exp(-ls)) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)


def sha(net):
    h = hashlib.sha256()
    for t in net.state_dict().values():
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_pt(path, data):
    part = path.with_suffix(".part")
    torch.save(data, part)
    part.replace(path)


def init_worker(key, actor):
    global TASK, ACTOR
    torch.set_num_threads(1)
    TASK = Task(key)
    ACTOR = actor


@torch.no_grad()
def collect(params):
    seed, shift, training = params
    env = TASK.env(seed, shift)
    gen = torch.Generator().manual_seed(60000000 + seed)
    data = []
    values = []
    hits = []
    try:
        for _ in range(TASK.horizon):
            obs = cv2.resize(env.render(), (84, 84), interpolation=cv2.INTER_AREA)
            mu, ls, v = ACTOR(torch.from_numpy(obs)[None])
            # The density is that of the sampled Gaussian. Only the command
            # reaching the environment is clipped, matching common PPO practice.
            if training:
                a = mu + ls.exp() * torch.randn(mu.shape, generator=gen)
                data.append((obs, a[0].numpy(), logprob(a, mu, ls).item(), v.item()))
            else:
                a = mu
            r, hit = env.step(a[0].clamp(-1, 1).numpy())
            values.append(r)
            hits.append(hit)
            if hit and not training:
                break
    finally:
        env.close()
    row = TASK.result(seed, values, hits)
    if not training:
        return row
    x, a, p, v = map(np.asarray, zip(*data))
    return row, (x, a, p, v, np.asarray(values))


def learn(model, opt, rolls, epochs, device):
    x, a, p, v, r = [np.stack(c) for c in zip(*rolls)]
    adv = np.zeros_like(v)
    # Fixed-horizon returns, with no bootstrapping across resets.
    gae = 0.0
    next_v = 0.0
    for t in reversed(range(v.shape[1])):
        gae = r[:, t] + 0.99 * next_v - v[:, t] + 0.99 * 0.95 * gae
        adv[:, t] = gae
        next_v = v[:, t]
    ret = v + adv
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    x, a, old, adv, ret = [
        torch.as_tensor(
            np.ascontiguousarray(q), device=device, dtype=torch.uint8 if i == 0 else torch.float32
        ).flatten(0, 1)
        for i, q in enumerate((x, a, p, adv, ret))
    ]
    losses = []
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(512):
            mu, ls, value = model(x[idx])
            ratio = torch.exp(logprob(a[idx], mu, ls) - old[idx])
            surrogate = torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
            value_loss = (value - ret[idx]).square().mean()
            loss = -surrogate.mean() + 0.5 * value_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
    return float(torch.stack(losses).mean()), len(losses)


def work(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(3072 if args.mode == "pretrain" else 110000 + args.seed)
    dim = 3 if args.task == "cube" else 2
    horizon = 300 if args.task == "pusht" else 50
    if args.mode == "online" and args.shift not in SHIFTS[args.task]:
        raise ValueError(args.shift)
    device = args.device
    actor = ActorCritic(dim).to(memory_format=torch.channels_last).eval().share_memory()
    model = ActorCritic(dim).to(device=device, memory_format=torch.channels_last)
    online = args.mode == "online"
    if online:
        src = torch.load(args.base, map_location="cpu", weights_only=True)
        assert src["task"] == args.task
        model.load_state_dict(src["state"])
        label = f"{args.shift}/run{args.seed}"
    else:
        label = "source"
    initial = sha(model)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    dest = args.out / args.task / label
    dest.mkdir(exist_ok=True, parents=True)
    source = dict(steps=int(src["steps"]), sha=initial) if online else {}
    batch = 10 if online else args.train_batch
    total = args.episodes if online else math.ceil(args.steps / horizon)
    period = 50 if online else max(1, round(100000 / horizon))

    def seed(i):
        return (4000000 + 100000 * args.seed if online else 8000000) + i + 1

    def sync():
        actor.load_state_dict(model.state_dict())

    history = []
    best = -1.0
    start = 0
    updates = 0
    best_step = 0
    path = dest / "resume.pt"
    if path.is_file():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["initial"] == initial
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(ck["cuda"])
        history = ck["history"]
        best = ck["best"]
        start = ck["episodes"]
        updates = ck["updates"]
        best_step = ck["best_step"]
    steps0 = start * horizon
    sync()
    print(
        "start",
        args.task,
        label,
        "device",
        device,
        "workers",
        args.workers,
        "resume",
        start,
        "steps",
        steps0,
    )
    begin = time.monotonic()
    shift = args.shift if online else "original"
    with ProcessPoolExecutor(
        args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=init_worker,
        initargs=(args.task, actor),
    ) as pool:

        def evaluate():
            nonlocal best, best_step
            base = 1000000 if online else 3000000
            n = args.eval_n if online else args.val_n
            rows = list(pool.map(collect, [(base + i, shift, False) for i in range(n)]))
            ev = evaluate_rows(rows)
            log = dict(
                episode=start, steps=start * horizon, updates=updates, eval=ev, sha=sha(model)
            )
            history.append(log)
            if not online:
                ck = dict(
                    task=args.task, state=model.state_dict(), steps=start * horizon, sha=log["sha"]
                )
                if ev["mean"] > best:
                    best = ev["mean"]
                    best_step = start * horizon
                    save_pt(dest / "best.pt", ck)
                save_pt(dest / f"step-{start * horizon}.pt", ck)
            print(
                "eval",
                start * horizon,
                ev["mean"],
                ev["success_rate"],
                "best",
                best_step,
                flush=True,
            )

        def persist():
            save_pt(
                path,
                dict(
                    initial=initial,
                    state=model.state_dict(),
                    opt=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                    episodes=start,
                    updates=updates,
                    history=history,
                    best=best,
                    best_step=best_step,
                ),
            )
            write_json(
                dest / "result.json",
                dict(
                    task=args.task,
                    shift=shift,
                    seed=args.seed,
                    method="ppo-ttt" if online else "ppo",
                    source=source,
                    initial_sha=initial,
                    episodes=start,
                    steps=start * horizon,
                    updates=updates,
                    eval_n=args.eval_n if online else args.val_n,
                    checkpoints=history,
                    batch_episodes=batch,
                    epochs=10 if online else args.train_epochs,
                    selected_step=best_step,
                    final_sha=sha(model),
                ),
            )

        if not history and online:
            evaluate()
            persist()
        while start < total:
            boundary = min(total, (start // period + 1) * period)
            if not online and start * horizon < 20000:
                boundary = min(boundary, math.ceil(20000 / horizon))
            n = min(batch, boundary - start)
            if online and n != 10:
                raise ValueError("PPO-TTT requires groups of 10 episodes")
            rows, rolls = zip(
                *pool.map(collect, [(seed(i), shift, True) for i in range(start, start + n)])
            )
            loss, nu = learn(model, opt, rolls, 10 if online else args.train_epochs, device)
            updates += nu
            sync()
            start += n
            sps = (start * horizon - steps0) / (time.monotonic() - begin)
            print(
                "train",
                start,
                start * horizon,
                "score",
                round(evaluate_rows(rows)["mean"], 5),
                "loss",
                round(loss, 6),
                "steps/s",
                round(sps, 2),
                flush=True,
            )
            if start == boundary:
                evaluate()
            if start == boundary or (online or start % (10 * batch) == 0):
                persist()
            # The source study does not specify the patience. Predeclare
            # eleven full validation intervals with no higher validation score.
            if (
                not online
                and args.task == "pusht"
                and start == boundary
                and start * horizon - best_step >= 1100000
            ):
                print("validation plateau", best_step)
                break
    if updates:
        assert sha(model) != initial
    print("complete", start, sha(model))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode", choices=["pretrain", "online"])
    a.add_argument("task", choices=SHIFTS)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--shift")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--base", type=Path)
    a.add_argument("--steps", type=int)
    a.add_argument("--episodes", type=int, default=500)
    a.add_argument("--eval-n", type=int, default=100)
    a.add_argument("--val-n", type=int, default=100)
    a.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--threads", type=int, default=3)
    a.add_argument("--train-batch", type=int, default=20)
    a.add_argument("--train-epochs", type=int, default=4)
    args = a.parse_args()
    if not args.steps:
        args.steps = 10000000 if args.task == "pusht" else 2000000
    work(args)
