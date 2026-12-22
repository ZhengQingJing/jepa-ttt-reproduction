"""Native paired JEPA planning, online updates and evaluation for all four tasks."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
import time
import numpy as np
import torch
from tasks import Task, SHIFTS, evaluate_rows, write_json
from adapt import Adapt, MODES, ADA, LOCAL, names_digest
from cem import CEM


def generator(seed):
    return torch.Generator(device="cuda").manual_seed(3000000 + seed)


def run_episode(task, adapt, planner, seed, shift, index, episodic):
    """Train on actual observations. Stop on success only for episodic AdaJEPA."""
    adapt.start_episode(index)
    env = task.env(seed, shift)
    rng = generator(seed)
    scores = []
    hits = []
    blocks = []
    frames = []
    try:
        # Keep native strides. Two-Room exposes an HWC view of contiguous CHW.
        # Forcing HWC-contiguous storage changes the ViT convolution layout
        # and can change CEM trajectories through bfloat16 rounding.
        image = env.render().copy(order="K")
        adapt.begin(image)
        frames.append(image)
        for i in range(task.horizon // 5):
            z = adapt.context(frames)[None]
            past = (
                torch.as_tensor(np.array(blocks[-2:]), device="cuda").view(1, -1, adapt.bd)
                if blocks
                else z.new_empty(1, 0, adapt.bd)
            )
            block = planner.plan(z, past, [rng])[0]
            images = []
            for j, command in enumerate(block):
                score, hit = env.step(command)
                scores.append(score)
                hits.append(hit)
                if episodic and hit:
                    return task.result(seed, scores, hits)
                if adapt.mode not in ADA or j == 4:
                    images.append(env.render().copy(order="K"))
            frames = (frames + [images[-1]])[-3:]
            blocks.append(block)
            adapt.add(block, images)
        return task.result(seed, scores, hits)
    finally:
        env.close()


@torch.no_grad()
def evaluate(task, planner, shift, n, chunk, first=1000000):
    result = []
    for index in range(0, n, chunk):
        seeds = range(first + index, first + min(n, index + chunk))
        m = len(seeds)
        with ExitStack() as scope:
            envs = []
            for s in seeds:
                e = task.env(s, shift)
                scope.callback(e.close)
                envs.append(e)
            rng = [generator(s) for s in seeds]
            history = deque([planner.p.frames(envs)], maxlen=3)
            old = deque(maxlen=2)
            values = [[] for _ in seeds]
            hits = [[] for _ in seeds]
            done = [False] * m
            for j in range(task.horizon // 5):
                z = torch.stack(list(history), 1)
                past = torch.stack(list(old), 1) if old else z.new_empty(m, 0, planner.p.block_dim)
                block = planner.plan(z, past, rng)
                for t in range(5):
                    for i, e in enumerate(envs):
                        if done[i]:
                            continue
                        r, h = e.step(block[i, t])
                        values[i].append(r)
                        hits[i].append(h)
                        done[i] = h
                    if all(done):
                        break
                if all(done):
                    break
                history.append(planner.p.frames(envs))
                old.append(torch.from_numpy(block.reshape(m, planner.p.block_dim)).cuda())
            result.extend(task.result(s, v, h) for s, v, h in zip(seeds, values, hits))
    return evaluate_rows(result)


def serialize(a):
    out = dict(
        modules={k: m.state_dict() for k, m in a.active.items()},
        updates=a.updates,
        presented=a.presented,
        dense=a.dense,
        losses=a.losses,
        store_n=a.store_n,
        rng=a.rng.bit_generator.state,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),
        pending=[(v.cpu().clone(), u.cpu().clone()) for v, u in a.pending],
    )
    if a.opt is not None:
        out["optimizer"] = a.opt.state_dict()
    if a.store_n:
        out["buf_z"] = a.buf_z[: a.store_n].cpu().clone()
        out["buf_a"] = a.buf_a[: a.store_n].cpu().clone()
    if a.raw is not None:
        a.raw.flush()
    return out


def restore(a, record):
    for k, m in a.active.items():
        m.load_state_dict(record["modules"][k])
    if a.opt is not None:
        a.opt.load_state_dict(record["optimizer"])
    a.updates = record["updates"]
    a.presented = record["presented"]
    a.dense = record["dense"]
    a.losses = record["losses"]
    a.store_n = record["store_n"]
    if a.store_n:
        a.buf_z[: a.store_n].copy_(record["buf_z"])
        a.buf_a[: a.store_n].copy_(record["buf_a"])
    a.pending = deque((v.cuda(), u.cuda()) for v, u in record["pending"])
    a.rng.bit_generator.state = record["rng"]
    torch.set_rng_state(record["torch_rng"])
    torch.cuda.set_rng_state(record["cuda_rng"])


def atomic(path, data):
    tmp = path.with_suffix(".part")
    torch.save(data, tmp)
    tmp.replace(path)


def config_dict(args, mode):
    return {
        **{
            k: v
            for k, v in vars(args).items()
            if k not in ("out", "modes", "seeds", "shifts")
            and not (k == "bound_rotated_target" and not v)
        },
        "mode": mode,
        "planner_horizon": 5,
        "block_size": 5,
    }


def run(args, task, p, shift, seed, mode, shared, frozen, episodic):
    cfg = dict(config_dict(args, mode), shift=shift, seed=seed)
    budget = args.ada_episodes if episodic else args.episodes
    root = args.out / task.key / shift / mode / f"run{seed}"
    root.mkdir(parents=True, exist_ok=True)
    report = root / "result.json"
    resume = root / "resume.pt"
    if report.exists():
        old = json.loads(report.read_text())
        if old["config"] != cfg:
            raise ValueError("Mismatched prior run")
        if old["complete"]:
            return
    torch.manual_seed(seed + 110000)
    np.random.seed(seed + 110000)
    a = Adapt(p, mode, seed, task.horizon, budget, root, resume.exists())
    plan = (
        CEM(p, args.samples, args.elites, args.iterations, not args.no_graph, a.rollout)
        if mode == "correction"
        else shared
    )
    result = dict(config=cfg, initial=a.ref, complete=False, online=[], checkpoints=[])
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        assert ck["report"]["config"] == cfg and ck["report"]["initial"] == a.ref
        restore(a, ck["learn"])
        result = ck["report"]
        del ck
    if not episodic and not result["checkpoints"]:
        result["checkpoints"].append(dict(episode=0, updates=0, eval=frozen))
    start = len(result["online"])
    clock = time.monotonic()
    print("START", task.key, shift, mode, seed, start, budget, flush=True)
    for i in range(start, budget):
        s = 1000000 + 10000 * seed + i if episodic else 4000000 + 100000 * seed + i + 1
        row = run_episode(task, a, plan, s, shift, i, episodic)
        ep = i + 1
        row["total_updates"] = a.updates
        result["online"].append(row)
        save = ep == budget or ep % args.period == 0
        if i == start or ep % 10 == 0 or save:
            print(
                "progress",
                mode,
                ep,
                "updates",
                a.updates,
                "loss",
                a.losses[-1:] or None,
                "s/ep",
                round((time.monotonic() - clock) / (ep - start), 3),
                flush=True,
            )
        if save:
            previous, changed = a.verify(ep)
            if episodic:
                result["episodic"] = evaluate_rows(result["online"])
            else:
                if mode in LOCAL and ep < args.period and not ep == budget:
                    raise RuntimeError("Invalid check boundary")
                ev = evaluate(task, plan, shift, args.eval_n, args.chunk)
                assert names_digest(p, a.correction) == previous
                result["checkpoints"].append(
                    dict(
                        episode=ep,
                        updates=a.updates,
                        dense=a.dense,
                        windows_seen=a.presented,
                        eval=ev,
                    )
                )
            result.update(
                complete=ep == budget,
                episode=ep,
                updates=a.updates,
                changed=changed,
                final=previous,
                loss_first=a.losses[:5],
                loss_last=a.losses[-5:],
            )
            if ep == budget:
                atomic(root / "weights.pt", {k: m.state_dict() for k, m in a.active.items()})
            write_json(report, result)
            last = result["episodic"] if episodic else result["checkpoints"][-1]["eval"]
            print(
                "EVAL",
                task.key,
                shift,
                mode,
                seed,
                ep,
                a.updates,
                last["mean"],
                last["success_rate"],
                changed,
                flush=True,
            )
        if ep < budget and (save or ep % args.save_period == 0):
            atomic(resume, dict(report=result, learn=serialize(a)))
    if resume.exists() and result["complete"]:
        resume.unlink()


def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    task = Task(args.task, args.bound_rotated_target)
    p = task.planner()
    init = {k: v.detach().cpu().clone() for k, v in p.model.state_dict().items()}
    shared = CEM(p, args.samples, args.elites, args.iterations, not args.no_graph)
    signature = names_digest(p)
    for shift in args.shifts or SHIFTS[args.task]:
        base = args.out / args.task / shift
        baseline = base / "frozen.json"
        spec = dict(
            samples=args.samples,
            elites=args.elites,
            iterations=args.iterations,
            task=args.task,
            shift=shift,
            n=args.eval_n,
            chunk=args.chunk,
            hashes=signature,
        )
        if args.bound_rotated_target:
            spec["bound_rotated_target"] = True
        if all(method in ("ada-trainable", "ada-frozen") for method in args.modes):
            # AdaJEPA produces an episode-average estimate. Its published
            # comparison uses the independently measured frozen benchmark.
            frozen = None
        elif baseline.exists():
            data = json.loads(baseline.read_text())
            if spec != data["spec"]:
                raise ValueError("Frozen protocol mismatch")
            frozen = data["eval"]
        else:
            frozen = evaluate(task, shared, shift, args.eval_n, args.chunk)
            write_json(baseline, dict(spec=spec, eval=frozen))
            print("FROZEN", args.task, shift, frozen["mean"], flush=True)
        for seed in args.seeds:
            for mode in args.modes:
                if mode == "frozen":
                    continue
                run(
                    args,
                    task,
                    p,
                    shift,
                    seed,
                    mode,
                    shared,
                    frozen,
                    mode in ["ada-frozen", "ada-trainable"],
                )
                # In-place reset preserves the parameter addresses used by CUDA graphs.
                p.model.load_state_dict(init)
                p.model.eval().requires_grad_(False)
                p.model.zero_grad(set_to_none=True)
                assert names_digest(p) == signature
                torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=list(SHIFTS))
    ap.add_argument("--shifts", nargs="+")
    ap.add_argument("--modes", nargs="+", choices=MODES, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--period", type=int, default=50)
    ap.add_argument("--ada-episodes", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--elites", type=int, default=32)
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--save-period", type=int, default=25)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument(
        "--bound-rotated-target",
        action="store_true",
        help="Diagnostic only. Bound the target after action rotation in PushT.",
    )
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args())
