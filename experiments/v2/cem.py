"""CEM with the reference rollout and optional graph replay.

Each captured graph evaluates just one round of proposals. The fixed input
tensors are overwritten on every call. No model or reward output is cached.
Weight casting is inside capture so TTT parameter writes remain visible.
"""

import torch


class CEM:
    def __init__(self, planner, samples=256, elites=32, iterations=6, graph=True, predict=None):
        self.p = planner
        self.samples = samples
        self.elites = elites
        self.iterations = iterations
        self.graph = graph
        self.predict = predict
        self.graphs = {}
        if not 1 <= self.elites <= self.samples:
            raise ValueError("bad elite count")
        self.discount = 0.99 ** torch.arange(1, 6, device="cuda")

    def round(self, z, old, mu, std, eps):
        n = len(z)
        ns = self.samples
        bd = self.p.block_dim
        cand = (mu[:, None] + std[:, None] * eps).clamp(-1, 1)
        base = z[:, None].expand(-1, ns, -1, -1).reshape(n * ns, z.shape[1], 192)
        hist = old[:, None].expand(-1, ns, -1, -1).reshape(n * ns, old.shape[1], bd)
        actions = cand.reshape(n * ns, 5, bd)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.predict is None:
                pred = self.p.rollout(base, hist, actions)
            else:
                pred = self.predict(base, hist, actions)
            vals = (self.p.head(pred).squeeze(-1).float() * self.discount).sum(1).reshape(n, ns)
        elite = cand.gather(
            1, vals.topk(self.elites, 1).indices[:, :, None, None].expand(-1, -1, 5, bd)
        )
        return (elite.mean(1), elite.std(1, unbiased=False).clamp(min=0.05))

    def captured(self, inputs):
        key = tuple((tuple(x.shape), x.dtype) for x in inputs)
        if key not in self.graphs:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fixed = [x.contiguous().clone() for x in inputs]
                for _ in range(2):
                    self.round(*fixed)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                out = self.round(*fixed)
            self.graphs[key] = graph, fixed, out
        graph, fixed, out = self.graphs[key]
        for dst, src in zip(fixed, inputs):
            dst.copy_(src)
        graph.replay()
        return out

    @torch.no_grad()
    def plan(self, z, past, generators, return_all=False):
        n = len(z)
        bd = self.p.block_dim
        mu = torch.zeros(n, 5, bd, device="cuda")
        std = torch.ones_like(mu)
        for _ in range(self.iterations):
            eps = torch.stack(
                [torch.randn(self.samples, 5, bd, device="cuda", generator=g) for g in generators]
            )
            inputs = (z, past, mu, std, eps)
            mu, std = self.captured(inputs) if self.graph else self.round(*inputs)
        if return_all:
            return mu.clone()
        return mu[:, 0].reshape(n, 5, self.p.action_dim).cpu().numpy()
