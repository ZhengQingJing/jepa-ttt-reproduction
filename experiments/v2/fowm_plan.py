"""Batch the official FOWM proposal and value computations on CUDA.

The actor, transitions, reward, and critics are the upstream TOLD modules.
Only one CEM refinement is captured. Critic pairs and the sampled elite
remain stochastic even in evaluation, as in the original implementation.
"""

import numpy as np
import torch


class BatchedFOWM:
    def __init__(self, agent, graph=True):
        self.agent = agent
        self.cfg = agent.cfg
        self.model = agent.model
        self.graph = graph
        self.cache = {}

    def refine(self, z, mean, std, pi_actions, critics):
        cfg = self.cfg
        n = len(z)
        h = cfg.horizon
        d = cfg.action_dim
        gaussian = torch.randn(h, n, cfg.num_samples, d, device=z.device)
        acts = torch.clamp(mean[:, :, None] + std[:, :, None] * gaussian, -1.0, 1.0)
        acts = torch.cat([acts, pi_actions], 2)
        count = acts.shape[2]
        state = z[:, None].expand(-1, count, -1).reshape(n * count, -1)
        weight = 1.0
        x = acts.reshape(h, n * count, d)
        value = 0.0
        for t in range(h):
            qs = self.model.Q(state, x[t], return_type="all")
            value = value - weight * cfg.uncertainty_cost * qs.std(0)
            state, reward = self.model.next(state, x[t])
            value = value + weight * reward
            weight = weight * cfg.discount
        pi = self.model.pi(state, cfg.min_std)
        qs = self.model.Q(state, pi, return_type="all")
        q = qs.view(cfg.num_q, n, count)
        pair = torch.gather(q, 0, critics[:, :, None].expand(-1, n, count)).amin(0)
        value = value.view(n, count) + weight * pair
        value = value - weight * cfg.uncertainty_cost * qs.std(0).view(n, count)
        ev, idx = value.nan_to_num(0).topk(cfg.num_elites, dim=1)
        ea = torch.gather(acts, 2, idx[None, :, :, None].expand(h, n, -1, d))
        s = torch.exp(cfg.temperature * (ev - ev.max(1, keepdim=True)[0]))
        s = s / s.sum(1, keepdim=True)
        w = s[None, :, :, None]
        denom = w.sum(2) + 1e-9
        m = (w * ea).sum(2) / denom
        st = torch.sqrt((w * (ea - m[:, :, None]) ** 2).sum(2) / denom)
        st = st.clamp(self.agent.std, cfg.max_std)
        return cfg.momentum * mean + (1 - cfg.momentum) * m, st, ea[0], s

    def replay(self, inputs):
        n = len(inputs[0])
        if n not in self.cache:
            # Capture does not consume random numbers from the deployed policy.
            before = torch.cuda.get_rng_state()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fixed = [x.contiguous().clone() for x in inputs]
                for _ in range(2):
                    self.refine(*fixed)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = self.refine(*fixed)
            torch.cuda.set_rng_state(before)
            self.cache[n] = graph, fixed, out
        graph, fixed, out = self.cache[n]
        for dst, x in zip(fixed, inputs):
            dst.copy_(x)
        graph.replay()
        return out

    @torch.no_grad()
    def act(self, images, t0, training):
        cfg = self.cfg
        n = len(images)
        h = cfg.horizon
        d = cfg.action_dim
        z = self.model.encode(torch.as_tensor(images, dtype=torch.float32, device="cuda"))
        npolicy = int(cfg.mixture_coef * cfg.num_samples)
        state = z[:, None].expand(-1, npolicy, -1).reshape(n * npolicy, -1)
        pi_actions = []
        for _ in range(h):
            pi = self.model.pi(state, cfg.min_std)
            pi_actions.append(pi.reshape(n, npolicy, d))
            state, _ = self.model.next(state, pi)
        pa = torch.stack(pi_actions)
        mean = torch.zeros(h, n, d, device=z.device)
        if not t0:
            mean[:-1].copy_(self.prev[1:])
        std = torch.full_like(mean, cfg.max_std)
        pairs = torch.as_tensor(
            np.array(
                [
                    [np.random.choice(cfg.num_q, 2, replace=False) for _ in range(n)]
                    for _ in range(cfg.iterations)
                ]
            ),
            device=z.device,
        )
        for i in range(cfg.iterations):
            args = (z, mean, std, pa, pairs[i].T)
            mean, std, elites, s = self.replay(args) if self.graph else self.refine(*args)
        self.prev = mean.clone()
        ids = [np.random.choice(cfg.num_elites, p=p) for p in s.cpu().numpy()]
        act = elites[torch.arange(n, device=z.device), torch.tensor(ids, device=z.device)]
        if training:
            act = act + std[0] * torch.randn(n, d, device=z.device)
        return act.clamp(-1.0, 1.0).cpu().numpy()
