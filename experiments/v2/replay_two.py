"""Evaluate a released adapted Two-Room model without running TTT again."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from tasks import ROOT, write_json
from common import model_init
from experiment import digest, evaluate, get_planner
from offline import weights

CORE = {"action_encoder", "predictor", "pred_proj"}


def load_and_check(model, folder, shift, run):
    ref = json.loads((ROOT / f"results/two-room-{shift}/run{run}/ttt.json").read_text())
    if digest(model, CORE) != ref["initial_predictor_sha"]:
        raise ValueError("The source predictor differs from the archived initial weights")
    fixed = {"encoder", "projector"}
    if digest(model, fixed) != ref["encoder_sha"]:
        raise ValueError("The source visual encoder differs from the archived weights")
    state = torch.load(
        folder / shift / f"run{run}/predictor.pt", weights_only=True, map_location="cpu"
    )
    expected = {k for k in model.state_dict() if k.split(".")[0] in CORE}
    if set(state) != expected:
        raise ValueError("Expected exactly the three adapted modules")
    model.load_state_dict({**model.state_dict(), **state}, strict=True)
    if (
        digest(model, CORE) != ref["last_predictor_sha"]
        or digest(model, fixed) != ref["encoder_sha"]
    ):
        raise ValueError("Deployment parameter digest mismatch")
    print("Verified", shift, run, ref["last_predictor_sha"])
    return ref["checkpoints"][-1]["eval"]["episodes"]


def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.check_only:
        model = model_init()
        for h in ["grid", "wave"]:
            for s in range(3):
                weights(model, ROOT / "models/scratch-weights.pt")
                load_and_check(model, args.models, h, s)
        return
    planner = get_planner("scratch")
    ref = load_and_check(planner.model, args.models, args.shift, args.run)
    count = args.starts
    seeds = list(range(1000000, 1000000 + count))
    if ref["seeds"][:count] != seeds:
        raise ValueError("Archived starts differ")
    with torch.no_grad():
        result = evaluate(planner, seeds, args.shift, chunk=4)
    diff = np.abs(
        np.asarray(ref["end_score"][:count]) - np.asarray(result["episodes"]["end_score"])
    )
    mismatches = int((diff > 1e-7).sum())
    report = dict(
        shift=args.shift,
        run=args.run,
        starts=count,
        eval=result,
        max_error=float(diff.max()),
        changed_starts=mismatches,
    )
    print(
        f"Terminal score {result['mean_end']:.6f}, goal hits {result['success_rate']:.1%}, changed starts {mismatches}/{count}"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, report)
    if args.strict and mismatches:
        raise ValueError("Evaluation differs from the archived scores")


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, default=ROOT / "runs/reference/two")
    ap.add_argument("--check-only", action="store_true", help="Verify all six weight sets on CPU")
    ap.add_argument("--shift", choices=["grid", "wave"], default="grid")
    ap.add_argument("--run", type=int, choices=[0, 1, 2], default=0)
    ap.add_argument("--starts", type=int, choices=range(4, 101, 4), default=100, metavar="N")
    ap.add_argument(
        "--strict", action="store_true", help="Require start-by-start numerical agreement"
    )
    ap.add_argument("--out", type=Path)
    run(ap.parse_args())
