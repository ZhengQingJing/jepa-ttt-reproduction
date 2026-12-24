"""Two-Room data-rich reference for JEPA-TTT v2 Appendix 12.4.

The collector commands the original noisy expert. It records the unrotated
commands available to the controller. Only the simulator gets the transformed
action. Training, reward fitting and evaluation run in separate processes.
"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tasks import Room  # Adds the local experiment dependencies to the import path.
from common import (
    TwoRoomEnv,
    ExpertPolicy,
    OfflineRenderer,
    grid_action,
    wave_action,
    model_init,
    head_init,
)
from experiment import Planner, evaluate, write_json
import offline

SHIFTS = {"grid": grid_action, "wave": wave_action, "original": None}
NUM_EPISODES = 3000
MAX_STEPS = 100


def digest(data):
    h = hashlib.sha256()
    for k in ("pos", "action", "offsets"):
        v = data[k]
        h.update(str((k, v.shape, v.dtype.str)).encode())
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def collect(path, shift):
    env = TwoRoomEnv()
    expert = ExpertPolicy(action_noise=2.0, action_repeat_prob=0.05, seed=170041)
    expert.set_env(env)
    transform = SHIFTS[shift]
    pos, cmd, offsets = [], [], [0]
    successes = 0
    try:
        for ep in range(NUM_EPISODES):
            _, info = env.reset(seed=100000 + ep)
            for _ in range(MAX_STEPS):
                state = info["state"].copy()
                action = expert.get_action(info)
                pos.append(state)
                cmd.append(action.copy())
                physical = action if transform is None else transform(action, state)
                _, _, hit, truncated, info = env.step(physical)
                if hit or truncated:
                    successes += int(hit)
                    break
            offsets.append(len(pos))
            if (ep + 1) % 250 == 0:
                print(shift, "episodes", ep + 1, "frames", len(pos), "hits", successes, flush=True)
    finally:
        env.close()
    data = dict(
        pos=np.asarray(pos, np.float32),
        action=np.asarray(cmd, np.float32),
        offsets=np.asarray(offsets, np.int64),
    )
    target = path / "trajectories.npz"
    temp = path / "trajectories.tmp.npz"
    np.savez_compressed(temp, **data)
    temp.replace(target)
    counts = np.diff(data["offsets"])
    write_json(
        path / "collection.json",
        dict(
            shift=shift,
            episodes=NUM_EPISODES,
            limit=MAX_STEPS,
            expert_seed=170041,
            first_seed=100000,
            last_seed=100000 + NUM_EPISODES - 1,
            rows=len(pos),
            hits=successes,
            windows=int(np.maximum(counts - 19, 0).sum()),
            data_sha256=digest(data),
        ),
    )


def load_and_check(path, shift):
    info = json.loads((path / "collection.json").read_text())
    with np.load(path / "trajectories.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    assert (
        info["shift"] == shift
        and info["episodes"] == NUM_EPISODES
        and info["data_sha256"] == digest(data)
    )
    assert data["pos"].shape == data["action"].shape == (info["rows"], 2)
    offsets = data["offsets"]
    lengths = np.diff(offsets)
    assert len(lengths) == NUM_EPISODES and offsets[0] == 0 and offsets[-1] == info["rows"]
    assert lengths.min() > 0 and lengths.max() <= MAX_STEPS
    assert np.isfinite(data["pos"]).all() and np.abs(data["action"]).max() <= 1.000001
    assert info["windows"] == int(np.maximum(lengths - 19, 0).sum())
    return data, info


def verify(data, shift):
    # An independent forward replay checks the wire format used for planning.
    ids = np.random.default_rng(116).choice(NUM_EPISODES, size=40, replace=False)
    n = 0
    for ep in ids:
        env = Room(100000 + int(ep), shift)
        try:
            env.env.reset(seed=100000 + int(ep))
            a, b = data["offsets"][ep : ep + 2]
            for i in range(a, b):
                np.testing.assert_array_equal(env.env.agent_position.numpy(), data["pos"][i])
                _, hit = env.step(data["action"][i])
                assert hit == (i == b - 1) or (not hit and i == b - 1 and b - a == MAX_STEPS)
                n += 1
        finally:
            env.close()
    print("Replayed 40 saved episodes and verified", n, "pre-action states", flush=True)
    return n


def run(args):
    torch.manual_seed(3072)
    torch.set_num_threads(1 if args.stage in ("collect", "verify") else 2)
    torch.set_float32_matmul_precision("high")
    path = args.out / args.shift
    path.mkdir(parents=True, exist_ok=True)
    if args.stage == "collect":
        if (path / "collection.json").exists():
            raise FileExistsError("Use a fresh folder for a new collection.")
        collect(path, args.shift)
    data, info = load_and_check(path, args.shift)
    if args.stage in ("collect", "verify"):
        count = verify(data, args.shift)
        if args.reference:
            assert args.shift == "original"
            with np.load(args.reference, allow_pickle=False) as other:
                assert digest(other) == info["data_sha256"]
            print("Byte-identical arrays to the original collection")
        write_json(
            path / "check.json", dict(data_sha256=info["data_sha256"], replayed=40, states=count)
        )
        return
    check = json.loads((path / "check.json").read_text())
    assert check["data_sha256"] == info["data_sha256"]
    # Restrict all offline outputs to this shift. Leave the original source
    # checkpoints untouched, including when --out is inside the checkout.
    for sub in ("models", "logs"):
        (path / sub).mkdir(exist_ok=True)
    model = model_init().cuda()
    if args.stage in ("train", "head"):
        env = TwoRoomEnv()
        try:
            env.reset(seed=17)
            renderer = OfflineRenderer(env)
            if args.stage == "train":
                # The 128-window batch stays intact. Recompute ViT activations
                # on the backward pass to lower peak memory on a shared GPU.
                if args.recompute:
                    model.encoder.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                key = info["data_sha256"] + ("-recompute" if args.recompute else "-direct")
                offline.pretrain(
                    model, renderer, data, root=path, resume_key=key, keep_epochs=args.keep_epochs
                )
            else:
                offline.weights(model, path / "models/scratch-weights.pt")
                offline.reward_model(model, renderer, data, "scratch", root=path)
        finally:
            env.close()
        return
    meta = torch.load(path / "logs/scratch-progress.pt", map_location="cpu", weights_only=True)
    assert meta["epoch"] == 20
    offline.weights(model, path / "models/scratch-weights.pt")
    reward = torch.load(path / "models/scratch-reward.pt", map_location="cpu", weights_only=True)
    head = head_init()
    head.load_state_dict(reward["head"], strict=True)
    planner = Planner(
        model.eval().requires_grad_(False),
        head.cuda().eval().requires_grad_(False),
        reward["mean"],
        reward["std"],
    )
    with torch.no_grad():
        assessment = evaluate(planner, list(range(1000000, 1000100)), args.shift, chunk=4)
    result = dict(
        task="two",
        shift=args.shift,
        collection=info,
        check=check,
        pretraining=meta,
        reward_mse=reward["val_mse"],
        reward_epoch=reward["epoch"],
        model_sha256=hashlib.sha256((path / "models/scratch-weights.pt").read_bytes()).hexdigest(),
        head_sha256=hashlib.sha256((path / "models/scratch-reward.pt").read_bytes()).hexdigest(),
        eval=assessment,
    )
    write_json(path / "reference.json", result)
    print("Score", assessment["mean_end"], "hit rate", assessment["success_rate"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("shift", choices=SHIFTS)
    p.add_argument("stage", choices=["collect", "verify", "train", "head", "evaluate"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recompute", action="store_true", help="Checkpoint ViT activations in training")
    p.add_argument(
        "--keep-epochs",
        type=int,
        choices=range(1, 21),
        nargs="+",
        default=[],
        metavar="EPOCH",
        help="Also save compact offline snapshots for projection diagnostics",
    )
    p.add_argument(
        "--reference", type=Path, help="Verify the unmodified collector against offline.npz"
    )
    run(p.parse_args())
