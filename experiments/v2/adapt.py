"""Trainable-component, sampling, and persistence controls from JEPA-TTT.

Every observation which enters an update comes from a deployment. The
evaluation loop only calls predict(), with no write access to the buffer.
"""

import collections
import hashlib
import numpy as np
import torch
from torch import nn
from common import SIGReg, normalize, amp, encode

MODES = (
    "frozen",
    "dense-replay",
    "sparse-replay",
    "action-only",
    "correction",
    "full",
    "sparse",
    "matched-sparse",
    "dense",
    "persistent",
    "reset",
    "ada-trainable",
    "ada-frozen",
    "ada-retained",
)
ADA = ("ada-trainable", "ada-frozen", "ada-retained")
LOCAL = ("persistent", "reset")
STREAM = ("sparse", "matched-sparse", "dense")
CORE = ("action_encoder", "predictor", "pred_proj")


def fingerprint(module):
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def names_digest(p, correction=None):
    named = {k: getattr(p.model, k) for k in (*CORE, "encoder", "projector")}
    named["reward"] = p.head
    if correction is not None:
        named["correction"] = correction
    return {k: fingerprint(v) for k, v in named.items()}


class Correction(nn.Module):
    """Identity at initialization. Each residual sees only causal commands."""

    def __init__(self, bd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(192 + 3 * bd, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, bd),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, a, mean, std):
        b, t, d = a.shape
        norm = ((a.view(b, t, 5, -1) - mean) / std).reshape(b, t, d)
        # Include the command being corrected and its two predecessors.
        # Zero here is the source mean, in normalized coordinates.
        padded = torch.nn.functional.pad(norm, (0, 0, 2, 0))
        history = torch.cat([padded[:, i : i + t] for i in range(3)], -1)
        delta = self.net(torch.cat([z.float(), history], -1))
        return ((norm + delta).view(b, t, 5, -1) * std + mean).clamp(-1.0, 1.0).reshape(b, t, d)


class Rollout:
    """The identical causal correction is used for training and evaluation."""

    def __init__(self, planner, correction=None):
        self.p = planner
        self.correction = correction

    def act_embed(self, z, a):
        if self.correction is not None:
            a = self.correction(z, a, self.p.mean, self.p.std)
        return self.p.action_embeddings(a)

    def rollout(self, z, past, actions):
        result = []
        for t in range(actions.shape[1]):
            a = torch.cat([past, actions[:, t : t + 1]], 1)[:, -3:]
            z = z[:, -3:]
            pred = self.p.model.predict(z, self.act_embed(z, a))[:, -1:]
            result.append(pred)
            z = torch.cat([z, pred], 1)
            past = a[:, -2:]
        return torch.cat(result, 1)


class Adapt(Rollout):
    def __init__(self, p, mode, seed, horizon, budget, folder, resume=False):
        super().__init__(p)
        self.mode = mode
        self.h = horizon
        self.bd = p.block_dim
        self.updates = 0
        self.presented = 0
        self.dense = 0
        self.pending = collections.deque()
        self.losses = []
        self.rng = np.random.default_rng(110000 + seed)
        self.raw = None
        self.store_n = 0
        self.active = {}
        model = p.model
        model.eval().requires_grad_(False)
        p.head.eval().requires_grad_(False)
        if mode == "correction":
            self.correction = Correction(self.bd).cuda()
            self.active = {"correction": self.correction}
        elif mode == "action-only":
            self.active = {"action_encoder": model.action_encoder}
        elif mode == "full":
            self.active = {k: getattr(model, k) for k in (*CORE, "encoder", "projector")}
            self.reg = SIGReg(17, 1024).cuda()
            # Recompute the ViT blocks on backward without splitting the batch.
            # This preserves cross-sample BatchNorm/SIGReg and avoids retaining
            # every intermediate activation on the shared GPU.
            model.encoder.gradient_checkpointing_enable({"use_reentrant": False})
            # Index the images once. Overlapping windows share the same rows.
            self.raw = np.memmap(
                folder / "frames.u8",
                mode="r+" if resume else "w+",
                shape=(budget * (horizon + 1), 224, 224, 3),
                dtype=np.uint8,
            )
        elif mode in ADA:
            self.active = {
                "last": model.predictor.transformer.layers[-1],
                "norm": model.predictor.transformer.norm,
            }
            if mode != "ada-frozen":
                self.active["projector"] = model.projector
        elif mode != "frozen":
            self.active = {k: getattr(model, k) for k in CORE}
        self.params = [v for module in self.active.values() for v in module.parameters()]
        for v in self.params:
            v.requires_grad_(True)
        self.opt = self.optimizer()
        self.original = None
        if mode in ("reset", "ada-trainable", "ada-frozen"):
            self.original = {
                n: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                for n, m in self.active.items()
            }
        self.buf_z = self.buf_a = None
        if mode in ("dense-replay", "action-only", "full", "correction", "sparse-replay"):
            capacity = budget * ((horizon // 5 - 2) if mode == "sparse-replay" else (horizon - 18))
            self.buf_z = (
                torch.empty(capacity, 4, dtype=torch.long)
                if self.raw is not None
                else torch.empty(capacity, 4, 192, device="cuda")
            )
            self.buf_a = torch.empty(capacity, 3, self.bd, device="cuda")
        self.ref = names_digest(p, self.correction)

    def optimizer(self):
        if self.mode in ADA or not self.params:
            return None
        return torch.optim.AdamW(self.params, lr=5e-5, weight_decay=1e-3)

    def start_episode(self, number):
        self.ep = number
        self.first = 0
        self.features = []
        self.blocks = []
        self.observations = []
        self.commands = []
        if self.mode in LOCAL:
            self.pending.clear()
        if self.original:
            for k, m in self.active.items():
                m.load_state_dict(self.original[k])
            self.opt = self.optimizer()

    @torch.no_grad()
    def observe(self, images):
        x = torch.as_tensor(np.stack([im.transpose(2, 0, 1) for im in images]), device="cuda")
        m = self.p.model
        with amp():
            if self.mode in ADA:
                return m.encoder(normalize(x)).last_hidden_state[:, 0].float()
            return encode(m, x).float()

    @torch.no_grad()
    def context(self, images):
        if self.mode in ADA:
            with amp():
                return self.p.model.projector(torch.cat(self.features[-3:])).float()
        if self.mode == "full":
            # The encoder just changed. Refresh even old keyframes.
            return self.observe(images[-3:])
        return torch.stack(self.observations[::5][-3:])

    def begin(self, image):
        if self.mode in ADA:
            self.features.append(self.observe([image]))
        elif self.raw is not None:
            self.raw[self.ep * (self.h + 1)] = image
        else:
            self.observations.append(self.observe([image])[0])

    def ada_update(self):
        # Episode-local adaptation reinitializes Adam at each replan.
        # The retained variant keeps only weights and normalization buffers.
        m = self.p.model
        t = len(self.blocks)
        width = min(3, t)
        with amp():
            z = m.projector(torch.cat(self.features)).unsqueeze(0)
            a = torch.as_tensor(np.stack(self.blocks), dtype=torch.float32, device="cuda").reshape(
                1, t, self.bd
            )
            loss = []
            for i in range(t - width + 1):
                pred = m.predict(
                    z[:, i : i + width], self.p.action_embeddings(a[:, i : i + width])
                )
                loss.append(
                    (pred.float() - z[:, i + 1 : i + 1 + width].detach().float()).square().mean()
                )
            loss = torch.stack(loss).mean()
        groups = [
            dict(
                params=[
                    p
                    for n, mod in self.active.items()
                    if n != "projector"
                    for p in mod.parameters()
                ],
                lr=5e-4,
            )
        ]
        if "projector" in self.active:
            groups.append(dict(params=m.projector.parameters(), lr=1e-5))
        opt = torch.optim.Adam(groups)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        self.updates += 1
        self.presented += t - width + 1
        self.losses.append(float(loss.detach()))

    def optimize(self, obs, a):
        m = self.p.model
        if self.raw is not None:
            # The same frames produce predictions and targets. Both branches
            # receive gradients in the full-model SIGReg control only.
            m.train()
            rgb = self.raw[obs.numpy().reshape(-1)]
            x = torch.from_numpy(rgb).permute(0, 3, 1, 2).cuda()
            with amp():
                z = encode(m, x).reshape(len(obs), 4, 192)
            targ = z[:, 1:].float()
        else:
            z = obs
            targ = obs[:, 1:].detach().float()
        with amp():
            pred = m.predict(z[:, :3], self.act_embed(z[:, :3], a))
        mse = (pred.float() - targ).square().mean()
        loss = mse
        if self.raw is not None:
            loss = loss + 0.09 * self.reg(z.float().transpose(0, 1))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.opt.step()
        m.eval()
        self.updates += 1
        self.losses.append(float(loss.detach()))

    def add(self, block, images):
        if self.mode in ADA:
            self.blocks = (self.blocks + [block.copy()])[-5:]
            self.features = (self.features + [self.observe([images[-1]])])[-6:]
            self.ada_update()
            return
        self.commands.extend(block.copy())
        n = len(self.commands)
        if self.raw is not None:
            off = self.ep * (self.h + 1)
            self.raw[off + n - 4 : off + n + 1] = np.stack(images)
        else:
            self.observations.extend(self.observe(images).unbind(0))
        stop = max(0, n + 1 - 19)
        delta = stop - self.first
        self.dense += delta
        if self.mode in ("sparse", "matched-sparse", "sparse-replay"):
            origins = [n - 15] * (delta if self.mode == "matched-sparse" else 1) if n >= 15 else []
        else:
            origins = list(range(self.first, stop))
        self.first = stop
        if not origins:
            return
        indices = np.array(origins, dtype=np.int64)
        times = indices[:, None] + np.arange(4) * 5
        if self.raw is not None:
            states = torch.from_numpy(times + off)
        else:
            # Index only new windows. This also handles the repeated origins
            # in compute-matched sparse streaming.
            states = torch.stack([self.observations[j] for j in times.flat]).view(-1, 4, 192)
        commands = np.stack(self.commands)[indices[:, None] + np.arange(15)]
        acts = torch.as_tensor(commands, device="cuda").view(-1, 3, self.bd)
        self.presented += len(origins)
        if self.buf_z is None:
            self.pending.extend(zip(states.unbind(0), acts.unbind(0)))
            batch = 8 if self.mode in LOCAL else 64
            if len(self.pending) >= batch:
                obs, a = zip(*(self.pending.popleft() for _ in range(batch)))
                self.optimize(torch.stack(obs), torch.stack(a))
        else:
            nxt = self.store_n + len(origins)
            self.buf_z[self.store_n : nxt] = states
            self.buf_a[self.store_n : nxt] = acts
            self.store_n = nxt
            if self.updates < self.dense // 64:
                ix = self.rng.choice(nxt, 64, replace=nxt < 64)
                self.optimize(self.buf_z[ix], self.buf_a[ix])

    def verify(self, episodes):
        if self.mode not in ADA:
            expected = episodes * (self.h - 18)
            assert self.dense == expected
            if self.mode in LOCAL:
                expected_updates = episodes * ((self.h - 18) // 8)
            elif self.mode == "sparse":
                expected_updates = episodes * (self.h // 5 - 2) // 64
            else:
                expected_updates = expected // 64
            assert self.updates == expected_updates, (self.mode, self.updates, expected_updates)
        if self.mode == "ada-retained":
            assert self.updates == episodes * (self.h // 5)
        assert np.isfinite(self.losses).all()
        current = names_digest(self.p, self.correction)
        changed = {key for key in current if current[key] != self.ref[key]}
        allowed = set(self.active) if self.mode not in ADA else {"predictor", "projector"}
        if self.mode == "ada-frozen":
            allowed = {"predictor"}
        assert changed <= allowed, (self.mode, changed, allowed)
        if self.updates and self.mode not in ("ada-frozen", "ada-trainable"):
            assert changed, (self.mode, "no weights changed")
        return current, sorted(changed)
