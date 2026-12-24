"""Score an unchanged Two-Room proposal swap using six fixed predictors.

The only inputs to the predictors are three RGB context frames, previous
commands and the proposed commands. Neither the source of a proposal nor
the shift identity is supplied to the scorer. Use one shared encoder.
"""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tasks import ROOT, Task, write_json
from adapt import CORE
from experiment import digest
from rank import Policy
from swap_proposal import SLOT, estimate, load, pool_arrays, reset

SHIFTS = ("grid", "wave")


def weights(args, p):
    keys = {k for k in p.init if k.split(".")[0] in CORE}
    initial = digest(p.p.model, CORE)
    fixed = digest(p.p.model, {"encoder", "projector"})
    bank = {}
    sha = {}
    for h in SHIFTS:
        for seed in range(3):
            key = f"{h}-run{seed}"
            record = load(ROOT / f"results/two-room-{h}/run{seed}/ttt.json")
            assert record["config"]["run"] == seed and record["checkpoints"][-1]["episode"] == 500
            assert record["initial_predictor_sha"] == initial and record["encoder_sha"] == fixed
            w = torch.load(
                args.models / h / f"run{seed}/predictor.pt", map_location="cpu", weights_only=True
            )
            assert set(w) == keys
            p.p.model.load_state_dict({**p.init, **w})
            sha[key] = digest(p.p.model, CORE)
            assert sha[key] == record["last_predictor_sha"]
            bank[key] = w
    p.p.model.load_state_dict(p.init)
    assert len(set(sha.values())) == 6
    return bank, sha


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    task = Task("two")
    cfg = SimpleNamespace(seed=0, samples=256, elites=32, iterations=6, eager=True)
    p = Policy(task, args.inputs, cfg, methods=("frozen",))
    p.switch("frozen")
    bank, sha = weights(args, p)
    for h in args.shifts:
        for seed in args.seeds:
            folder = args.inputs / f"rank/two/{h}/run{seed}"
            orig = load(folder / "ranking.json")
            changes = load(args.edits / f"proposal-swap/{h}/run{seed}.json")
            assert orig["complete"] and changes["slot"] == SLOT
            assert changes["source_parameters"] == p.base
            assert changes["seed"] == seed and changes["shift"] == h
            assert len(changes["states"]) == len(orig["states"]) == 32
            batches = []
            out = []
            for first in range(0, 32, 4):
                states = orig["states"][first : first + 4]
                swapped = changes["states"][first : first + 4]
                prefixes = []
                inputs = []
                old = []
                new = []
                for st, ch in zip(states, swapped):
                    assert (st["seed"], st["context_sha"]) == (ch["seed"], ch["context_sha"])
                    pre, plans, _ = pool_arrays(folder, st)
                    env, images = reset(task, h, st, pre)
                    env.close()
                    inputs.extend(images)
                    prefixes.append(pre)
                    old.append(plans)
                    replaced = plans.copy()
                    replaced[SLOT] = np.asarray(ch["proposal"], dtype=np.float32)
                    new.append(replaced)
                    out.append(
                        dict(
                            seed=st["seed"],
                            context_sha=st["context_sha"],
                            proposal_sha=hashlib.sha256(replaced[SLOT].tobytes()).hexdigest(),
                            predictions={},
                        )
                    )
                z = p.latent(inputs).view(4, 3, -1)
                previous = torch.as_tensor(np.stack(prefixes), device="cuda").flatten(2)
                sets = [torch.as_tensor(np.stack(x), device="cuda") for x in [old, new]]
                batches.append((z, previous, sets))
            for key, w in [("frozen", {}), *bank.items()]:
                # Holding image features and the two command banks fixed lets
                # the six predictor checkpoints differ only in their scores.
                p.p.model.load_state_dict({**p.init, **w})
                for batch_id, (z, prev, sets) in enumerate(batches):
                    before, after = [estimate(p, z, prev, x) for x in sets]
                    keep = [j for j in range(16) if j != SLOT]
                    np.testing.assert_allclose(before[:, keep], after[:, keep], atol=1e-5, rtol=0)
                    for j in range(4):
                        i = batch_id * 4 + j
                        pair = {"before": before[j].tolist(), "after": after[j].tolist()}
                        if key in ("frozen", f"{h}-run{seed}"):
                            # The original two selectors are positive checks.
                            name = "frozen" if key == "frozen" else "dense-replay"
                            ctrl = changes["states"][i]["predictions"][name]
                            for phase in pair:
                                np.testing.assert_allclose(
                                    pair[phase], ctrl[phase], atol=1e-5, rtol=0
                                )
                                assert np.argmax(pair[phase]) == np.argmax(ctrl[phase])
                        out[i]["predictions"][key] = pair
            path = args.out / f"cross-selectors/{h}/run{seed}.json"
            write_json(
                path, dict(task="two", shift=h, seed=seed, slot=SLOT, weights=sha, states=out)
            )
            print("verified", h, seed, len(out), "states x 7 selectors", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "results/v2/records")
    parser.add_argument("--edits", type=Path, default=ROOT / "results/v2/records")
    parser.add_argument("--models", type=Path, default=ROOT / "runs/reference/two")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/v2")
    parser.add_argument("--shifts", nargs="+", choices=SHIFTS, default=SHIFTS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=[0, 1, 2], default=[0, 1, 2])
    run(parser.parse_args())
