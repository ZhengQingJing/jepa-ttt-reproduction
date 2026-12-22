"""Counterfactual validity of the PushT action-rotation plan pools.

Replay each prefix and all sixteen *unchanged* candidate command sequences
under both input conventions. A different prefix state is allowed across
conventions. Require pixel identity across replays within one convention.
No controller is refit here. This test measures whether a candidate set can
distinguish any physical outcomes, independently of a learned scorer.
"""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import torch

from tasks import Task, write_json


def advance(env, actions):
    values = []
    done = False
    value = None
    for block in actions:
        if not done:
            for cmd in block.reshape(5, 2):
                value, done = env.step(cmd)
                if done:
                    break
        values.append(value)
    return values, done


def replay(task, seed, prefix, plans):
    fingerprint = None
    returns = []
    for candidate in plans:
        env = task.env(seed, "action")
        try:
            observed = [env.render().copy()]
            for block in prefix:
                _, hit = advance(env, [block])
                observed.append(env.render().copy())
                if hit:
                    return None
            digest = hashlib.sha256(np.stack(observed).tobytes()).hexdigest()
            if fingerprint is None:
                fingerprint = digest
            assert fingerprint == digest
            values, _ = advance(env, candidate)
            returns.append(float(np.dot(values, .99 ** np.arange(1, 6))))
        finally:
            env.close()
    comparable = sum(abs(x - y) > 1e-6 for x, y in combinations(returns, 2))
    return dict(context_sha=fingerprint, actual=returns, valid_pairs=comparable,
                best=max(returns), worst=min(returns), spread=max(returns)-min(returns))


def main(args):
    torch.set_num_threads(1)
    d = json.loads((args.pool/"ranking.json").read_text())
    c = d["config"]
    assert d["complete"] and c["task"] == "pusht" and c["shift"] == "action"
    raw, clipped = Task("pusht"), Task("pusht", bound_rotated_target=True)
    rows = []
    for st in d["states"]:
        seed = st["seed"]
        bank = np.load(args.pool/f"seed-{seed}.npz", allow_pickle=False)
        a = replay(raw, seed, bank["prefix"], bank["candidates"])
        b = replay(clipped, seed, bank["prefix"], bank["candidates"])
        assert a is not None and a["context_sha"] == st["context_sha"]
        np.testing.assert_allclose(a["actual"], st["actual"], rtol=0, atol=1e-8)
        rows.append(dict(seed=seed, raw=a, bounded=b))
    summary = {}
    for key in ("raw", "bounded"):
        vals = [r[key] for r in rows if r["bounded"] is not None]
        summary[key] = dict(states=len(vals), events=len(vals)*16,
                            nonconstant=sum(v["valid_pairs"]>0 for v in vals),
                            valid_pairs=sum(v["valid_pairs"] for v in vals),
                            mean_spread=float(np.mean([v["spread"] for v in vals])),
                            mean_best=float(np.mean([v["best"] for v in vals])))
    write_json(args.out,dict(config=c,summary=summary,states=rows))
    print(summary, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args())
