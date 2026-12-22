"""Numerical equivalence checks using the real Two-Room world model and simulator."""

import argparse
from pathlib import Path
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import tempfile
import torch
import numpy as np
from tasks import Task, ROOT, write_json
from adapt import Adapt, Correction, fingerprint
from cem import CEM
from run_jepa import generator, run_episode


def main(args):
    torch.manual_seed(49102)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    task = Task("two")
    planner = task.planner()
    cfg = planner.block_dim
    compiled = CEM(planner)
    raw = CEM(planner, graph=False)
    z = torch.randn((1, 3, 192), device="cuda")
    commands = torch.randn((1, 2, cfg), device="cuda").clamp(-1, 1)
    corr = Correction(cfg).cuda()
    corrected = corr(z[:, :2], commands, planner.mean, planner.std)
    torch.testing.assert_close(corrected, commands, atol=2e-7, rtol=1e-6)
    ref = planner.plan(z, commands, [generator(107)])
    test = compiled.plan(z, commands, [generator(107)])
    np.testing.assert_allclose(test, ref, atol=1e-6)
    # Mutate and restore a tensor in memory only, to test graph freshness.
    with torch.no_grad():
        value = next(planner.model.action_encoder.parameters())
        backup = value.clone()
        value.zero_()
        expected = raw.plan(z, commands, [generator(107)])
        changed = compiled.plan(z, commands, [generator(107)])
        value.copy_(backup)
    np.testing.assert_allclose(expected, changed, atol=1e-6)
    assert np.abs(changed - test).max() > 1e-4
    results = dict(
        cem_max_error=float(np.abs(test - ref).max()),
        cem_after_intervention_max_error=float(np.abs(changed - expected).max()),
        intervention_effect=float(np.abs(test - changed).max()),
    )
    saved = {k: v.detach().cpu().clone() for k, v in planner.model.state_dict().items()}
    original = json.loads(
        (ROOT / "results/additional/episodic-baseline/grid/trainable/run0.json").read_text()
    )
    with tempfile.TemporaryDirectory() as tmp:
        a = Adapt(planner, "ada-trainable", 0, 50, 100, Path(tmp))
        discrepancies = []
        for i, r in enumerate(original["episodes"][: args.starts]):
            now = run_episode(task, a, compiled, r["seed"], "grid", i, True)
            assert now["steps"] == r["steps"] and now["success"] == r["success"]
            discrepancies.append(
                max(abs(now["score"] - r["end_score"]), abs(now["peak_score"] - r["peak_score"]))
            )
        results.update(ada_starts=len(discrepancies), ada_max_error=max(discrepancies))
        assert max(discrepancies) < 1e-6
        # Default Flash Attention backward is nondeterministic even between
        # two identical eager steps. Isolate activation recomputation using
        # a deterministic backward in both sides of this equivalence test.
        torch.use_deterministic_algorithms(True)
        originals = []
        for enabled in (False, True):
            planner.model.load_state_dict(saved)
            torch.manual_seed(40002)
            learner = Adapt(planner, "full", 0, 50, 1, Path(tmp))
            if not enabled:
                planner.model.encoder.gradient_checkpointing_disable()
            # Compare gradients at a smaller batch to keep this test lightweight.
            # Real deployments use all 64 examples per update.
            learner.raw[:51] = np.random.default_rng(7).integers(
                0, 256, size=(51, 224, 224, 3), dtype=np.uint8
            )
            ids = torch.arange(8)[:, None] + 5 * torch.arange(4)
            block = torch.rand(8, 3, cfg, device="cuda") * 2 - 1
            learner.optimize(ids, block)
            originals.append((learner.losses[-1], fingerprint(planner.model)))
            del learner
        results["full_checkpoint_losses"] = [i[0] for i in originals]
        results["full_update_matches"] = originals[0][1] == originals[1][1]
        assert results["full_update_matches"]
    print(results)
    write_json(args.output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
