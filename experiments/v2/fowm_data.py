"""Convert existing source trajectories to five-command FOWM transitions.

The archived image row at i precedes command i. A usable block therefore
needs rows i through i+5 from one episode. Keep the offsets even for short
episodes, so a sequence sampler can never join unrelated trajectories.
"""

import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
cv2.setNumThreads(0)


def source_arrays(task, source):
    folder = source / task
    if task == "two":
        from common import score, TwoRoomEnv

        data = np.load(source / "two" / "offline.npz")
        env = TwoRoomEnv()
        env.reset(seed=100000)
        import torch

        torch.set_num_threads(1)

        def render(i):
            return env._render_frame(torch.from_numpy(pos[i])).numpy().transpose(1, 2, 0)

        pos = data["pos"]
        return data["offsets"], data["action"], score(pos), render
    if task == "pusht":
        data = np.load(folder / "packed" / "meta.npz")
        images = np.load(folder / "packed" / "frames.npy", mmap_mode="r")
        return data["offsets"], data["action"], data["score"], images.__getitem__

    def read(name):
        return np.load(folder / (name + ".npy"), mmap_mode="r")

    if task == "cube":
        a, p, images = read("action"), read("pos"), read("rgb")
        y = np.exp(-np.linalg.norm(p - [0.425, 0.0, 0.12], axis=-1) / 0.10)
    elif task == "reacher":
        a, p, images = read("actions"), read("qpos"), read("pixels")
        q = (p + np.pi) % (2 * np.pi) - np.pi
        y = np.exp(-np.mean(q**2, axis=-1) / 2)
    else:
        raise ValueError(task)
    assert p.shape[:2] == a.shape[:2] == images.shape[:2]
    images = images.reshape(-1, 224, 224, 3)
    return (
        np.arange(len(a) + 1) * a.shape[1],
        a.reshape(-1, a.shape[-1]),
        y.reshape(-1),
        images.__getitem__,
    )


def convert(task, source, out):
    offsets, actions, rewards, frame = source_arrays(task, source)
    assert len(offsets) == 3001 and offsets[-1] == len(actions) == len(rewards)
    lengths = (np.diff(offsets) - 1) // 5
    selected = np.flatnonzero(lengths > 0)
    nb = int(lengths[selected].sum())
    out.mkdir(exist_ok=True, parents=True)
    if (out / "complete.json").exists():
        raise FileExistsError(out)
    print(task, "usable episodes", len(selected), "blocks", nb, flush=True)
    frames = np.lib.format.open_memmap(
        out / "frames.npy", mode="w+", dtype=np.uint8, shape=(nb + len(selected), 3, 84, 84)
    )
    blocks = np.empty((nb, 5 * actions.shape[1]), np.float32)
    values = np.empty(nb, np.float32)
    starts = [0]
    for j, i in enumerate(selected):
        start, stop = offsets[i : i + 2]
        n = int(lengths[i])
        ix = int(starts[-1])
        assert start + 5 * n < stop
        for k in range(n + 1):
            t = start + 5 * k
            rgb = frame(t)
            frames[ix + j + k] = cv2.resize(rgb, (84, 84), interpolation=cv2.INTER_AREA).transpose(
                2, 0, 1
            )
        blocks[ix : ix + n] = actions[start : start + 5 * n].reshape(n, -1)
        # The paper specifies oracle scores but omits within-block aggregation.
        # Use the score at block end for both source and deployment.
        values[ix : ix + n] = rewards[start + 5 : start + 5 * n + 1 : 5]
        starts.append(ix + n)
        if (j + 1) % 500 == 0:
            print("episodes", j + 1, "blocks", ix + n, flush=True)
    assert starts[-1] == nb and np.isfinite(values).all() and np.abs(blocks).max() <= 1.00001
    frames.flush()
    np.savez(
        out / "transitions.npz", action=blocks, reward=values, offsets=starts, episodes=selected
    )
    report = dict(
        task=task,
        episodes=len(selected),
        blocks=nb,
        image_rows=len(frames),
        dropped=3000 - len(selected),
        short_sequences=int((lengths[selected] < 5).sum()),
        min_reward=float(values.min()),
        max_reward=float(values.max()),
        block_size=5,
        score="block_end",
        image_size=84,
    )
    (out / "complete.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["two", "reacher", "cube", "pusht"])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    convert(a.task, a.source, a.output / a.task)
