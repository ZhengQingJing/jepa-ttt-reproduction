"""Common-state candidate ranking and reward calibration, JEPA-TTT v2 §15.

A model receives RGB context and raw commands only. The scoring oracle
runs AFTER proposal generation and is never consulted for updates.
"""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from tasks import Task, SHIFTS, write_json
from adapt import Correction, Rollout, names_digest
from cem import CEM
from common import amp, encode
from run_jepa import generator

METHODS = (
    "frozen",
    "dense-replay",
    "action-only",
    "full",
    "sparse-replay",
    "correction",
    "ada-retained",
)


def process(env, actions, allow_hold):
    values = []
    imgs = []
    hit = False
    steps = 0
    score = None
    for block in actions:
        for command in block.reshape(5, -1):
            if hit:
                break
            score, hit = env.step(command)
            steps += 1
        values.append(score)
        imgs.append(env.render().copy(order="K"))
        if hit and not allow_hold:
            break
    return imgs, values, hit, steps


def same_pixels(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def reset_context(task, shift, seed, prefix):
    env = task.env(seed, shift)
    try:
        first = env.render().copy(order="K")
        observed, _, hit, _ = process(env, prefix, False)
        if hit:
            raise ValueError("Invalid terminal prefix")
        return env, [first] + observed
    except BaseException:
        env.close()
        raise


def rank_metrics(estimate, actual):
    i, j = np.triu_indices(len(actual), k=1)
    true = actual[i] - actual[j]
    pred = estimate[i] - estimate[j]
    mask = np.abs(true) > 1e-6
    correct = int(np.count_nonzero(pred[mask] * true[mask] > 0))
    k = int(np.argmax(estimate))
    return dict(
        valid_pairs=int(mask.sum()),
        correct_pairs=correct,
        accuracy=correct / int(mask.sum()) if mask.any() else None,
        chosen=k,
        regret=float(np.max(actual) - actual[k]),
        selected_return=float(actual[k]),
    )


class Policy:
    # Only one copy of the LeWM backbone is live. CEM sees in-place parameter
    # updates when the checkpoint changes. Do not mix per-episode AdaJEPA with
    # the retained-weights variant in this comparison.
    def __init__(self, task, folder, settings, methods=METHODS):
        self.task = task
        self.p = task.planner()
        self.init = {k: v.detach().cpu().clone() for k, v in self.p.model.state_dict().items()}
        self.base = names_digest(self.p)
        self.cfg = settings
        self.weights = {}
        self.manifest = {}
        self.correction = Correction(self.p.block_dim).cuda().eval()
        for key in methods[1:]:
            if key == "dense-replay" and getattr(settings, "archived_two", None) is not None:
                self._archived_two(settings)
                continue
            sub = folder / key / f"run{settings.seed}"
            info = json.loads((sub / "result.json").read_text())
            assert info["complete"]
            assert all(info["initial"][k] == v for k, v in self.base.items())
            assert info["config"]["seed"] == settings.seed
            self.weights[key] = torch.load(
                sub / "weights.pt", map_location="cpu", weights_only=True
            )
            self.manifest[key] = info
        self._adapter = Rollout(self.p, self.correction)
        self.normal = CEM(
            self.p, settings.samples, settings.elites, settings.iterations, not settings.eager
        )
        self.corrected = CEM(
            self.p,
            settings.samples,
            settings.elites,
            settings.iterations,
            not settings.eager,
            self._adapter.rollout,
        )
        self.active = None

    def _archived_two(self, settings):
        """Reuse the exact 500-episode Two-Room run for the long-horizon pool."""
        from tasks import ROOT
        from adapt import CORE
        from experiment import digest

        assert self.task.key == "two" and settings.shift in ("grid", "wave")
        rec = (
            ROOT / "results" / ("two-room-" + settings.shift) / f"run{settings.seed}" / "ttt.json"
        )
        ref = json.loads(rec.read_text())
        assert ref["config"]["run"] == settings.seed
        assert ref["checkpoints"][-1]["episode"] == 500
        assert digest(self.p.model, CORE) == ref["initial_predictor_sha"]
        assert digest(self.p.model, {"encoder", "projector"}) == ref["encoder_sha"]
        flat = torch.load(settings.archived_two, map_location="cpu", weights_only=True)
        assert set(flat) == {k for k in self.init if k.split(".")[0] in CORE}
        self.p.model.load_state_dict({**self.init, **flat})
        assert digest(self.p.model, CORE) == ref["last_predictor_sha"]
        expected = names_digest(self.p)
        self.p.model.load_state_dict(self.init)
        self.weights["dense-replay"] = {
            k: {n.split(".", 1)[1]: v for n, v in flat.items() if n.startswith(k + ".")}
            for k in CORE
        }
        self.manifest["dense-replay"] = dict(episode=500, final=expected)

    def switch(self, key):
        if self.active == key:
            return
        self.p.model.load_state_dict(self.init)
        if key != "frozen":
            for k, state in self.weights[key].items():
                if k == "last":
                    module = self.p.model.predictor.transformer.layers[-1]
                elif k == "norm":
                    module = self.p.model.predictor.transformer.norm
                elif k == "correction":
                    module = self.correction
                else:
                    module = getattr(self.p.model, k)
                module.load_state_dict(state, strict=True)
            hashes = names_digest(self.p, self.correction if key == "correction" else None)
            assert hashes == self.manifest[key]["final"], key
        self.plan = self.corrected if key == "correction" else self.normal
        self.active = key

    @torch.no_grad()
    def latent(self, frames):
        x = torch.as_tensor(np.stack([im.transpose(2, 0, 1) for im in frames]), device="cuda")
        with amp():
            return encode(self.p.model, x).float()

    @torch.no_grad()
    def make_context(self, seed, shift):
        self.switch("frozen")
        env = self.task.env(seed, shift)
        try:
            frames = [env.render().copy(order="K")]
            gen = generator(seed)
            blocks = []
            for t in range(2):
                z = self.latent(frames).unsqueeze(0)
                old = (
                    torch.as_tensor(np.stack(blocks), device="cuda").view(1, t, -1)
                    if t
                    else z.new_empty((1, 0, self.p.block_dim))
                )
                block = self.plan.plan(z, old, [gen])[0]
                blocks.append(block)
                more, _, hit, _ = process(env, [block], False)
                if hit:
                    return None
                frames.extend(more)
            return np.stack(blocks), frames
        finally:
            env.close()

    @torch.no_grad()
    def propose(self, contexts):
        bank = []
        old = torch.as_tensor(np.stack([x[1] for x in contexts]), device="cuda").flatten(2)
        for key in METHODS:
            self.switch(key)
            z = self.latent([frame for x in contexts for frame in x[2]]).view(len(contexts), 3, -1)
            # Common CEM draws let dynamics drive the difference in proposals.
            bank.append(
                self.plan.plan(z, old, [generator(x[0] + 301) for x in contexts], return_all=True)
                .cpu()
                .numpy()
            )
        extras = np.stack(
            [
                np.random.default_rng(x[0] + 509)
                .uniform(-1.0, 1.0, size=(9, 5, self.p.block_dim))
                .astype(np.float32)
                for x in contexts
            ]
        )
        return np.concatenate([np.stack(bank, axis=1), extras], axis=1)

    @torch.no_grad()
    def assess(self, contexts, candidates, observed, values, actual):
        n = len(contexts)
        old = torch.as_tensor(np.stack([x[1] for x in contexts]), device="cuda").flatten(2)
        a = torch.as_tensor(candidates, device="cuda").flatten(0, 1)
        outputs = [{} for _ in range(n)]
        scale = 10 if self.task.key == "pusht" else 1
        calibration = {}
        for key in METHODS:
            self.switch(key)
            z = self.latent([f for x in contexts for f in x[2]]).view(n, 3, -1)
            fn = self._adapter.rollout if key == "correction" else self.p.rollout
            with amp():
                pred = fn(z.repeat_interleave(16, 0), old.repeat_interleave(16, 0), a)
                predicted = (
                    self.p.head(pred).squeeze(-1).float() / scale * self.plan.discount
                ).sum(-1)
            est = predicted.view(n, 16).cpu().numpy()
            # Only full-model and retained AdaJEPA change the image embedding.
            ck = key if key in ("full", "ada-retained") else "fixed"
            if ck not in calibration:
                heads = []
                for i in range(0, len(observed), 32):
                    latent = self.latent(observed[i : i + 32])
                    with amp():
                        heads.extend(
                            (self.p.head(latent).flatten().float() / scale).cpu().tolist()
                        )
                calibration[ck] = np.square(np.array(heads).reshape(n, 16, 5) - values).mean(
                    (1, 2)
                )
            for j in range(n):
                out = rank_metrics(est[j], actual[j])
                out.update(
                    predicted=est[j].tolist(),
                    reward_mse=float(calibration[ck][j]),
                    own_plan_return=float(actual[j, METHODS.index(key)]),
                )
                outputs[j][key] = out
        return outputs


def driver(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    task = Task(args.task)
    root = args.out / args.task / args.shift / f"run{args.seed}"
    root.mkdir(parents=True, exist_ok=True)
    out = root / "ranking.json"
    policy = Policy(task, args.models / args.task / args.shift, args)
    episodes = {v["episode"] for v in policy.manifest.values()}
    assert len(episodes) == 1
    config = dict(
        task=args.task,
        shift=args.shift,
        seed=args.seed,
        states=args.states,
        samples=args.samples,
        elites=args.elites,
        iterations=args.iterations,
        trained_episodes=episodes.pop(),
        order=METHODS,
        random_plans=9,
        discount=0.99,
    )
    data = dict(config=config, states=[], excluded=[], complete=False)
    if out.exists():
        data = json.loads(out.read_text())
        assert data["config"] == json.loads(json.dumps(config))
    seed = 6000000 + 10000 * args.seed + len(data["states"]) + len(data["excluded"])
    while len(data["states"]) < args.states:
        batch = min(args.chunk, args.states - len(data["states"]))
        ctx = []
        while len(ctx) < batch:
            item = policy.make_context(seed, args.shift)
            if item is None:
                data["excluded"].append(seed)
            else:
                ctx.append((seed, *item))
            seed += 1
        proposals = policy.propose(ctx)
        seen = []
        values = []
        for i, (s, pre, frames) in enumerate(ctx):
            for plan in proposals[i]:
                env, new = reset_context(task, args.shift, s, pre)
                try:
                    assert same_pixels(frames, new), (s, "context could not be restored")
                    imgs, scores, _, _ = process(env, plan, True)
                    values.append(scores)
                    seen.extend(imgs)
                finally:
                    env.close()
        v = np.asarray(values).reshape(batch, 16, 5)
        actual = v @ np.power(0.99, np.arange(1, 6))
        rows = policy.assess(ctx, proposals, seen, v, actual)
        for i, (s, pre, frames) in enumerate(ctx):
            sha = hashlib.sha256(np.stack(frames).tobytes()).hexdigest()
            state = dict(
                seed=s,
                context_sha=sha,
                prefix=pre.tolist(),
                actual=actual[i].tolist(),
                best=float(actual[i].max()),
                replay_checks=16,
                methods=rows[i],
            )
            np.savez_compressed(
                root / f"seed-{s}.npz", prefix=pre, candidates=proposals[i], scores=v[i]
            )
            data["states"].append(state)
        data["complete"] = len(data["states"]) == args.states
        write_json(out, data)
        print(
            "rank", args.task, args.shift, args.seed, len(data["states"]), args.states, flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=SHIFTS)
    p.add_argument("shift")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument(
        "--archived-two", type=Path, help="Original episode-500 predictor.pt for Two-Room"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--states", type=int, default=32)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--elites", type=int, default=32)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--eager", action="store_true")
    driver(p.parse_args())
