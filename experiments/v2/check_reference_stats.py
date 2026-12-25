"""Read-only Two-Room validation probe for the offline visual projection.

Keep all learned tensors and the prediction projection fixed. Change only
the statistics used to normalize the visual projection's intermediate
features. The calibration and inspection batches come from disjoint
trajectories. This is not a replacement for the benchmark evaluation.
"""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from tasks import write_json
from common import model_init, amp, normalize, TwoRoomEnv, OfflineRenderer
from experiment import digest as model_digest
from shift_reference import load_and_check


def partitions(offsets):
    # Recreate the same window split as src/offline.py. Additional trajectory
    # exclusion applies only to the diagnostic calibration set.
    candidates = np.concatenate(
        [
            np.arange(a, b - 19, dtype=np.int64)
            for a, b in zip(offsets[:-1], offsets[1:])
            if b - a >= 20
        ]
    )
    ids = np.random.default_rng(3072).permutation(candidates)
    n = int(0.90 * len(ids))
    inspect = ids[n : n + 3 * 128]
    track = lambda v: np.searchsorted(offsets, v, side="right") - 1
    source = ids[:n]
    allowed = source[~np.isin(track(source), np.unique(track(inspect)))]
    calibrate = allowed[: 8 * 128]
    assert not np.intersect1d(track(calibrate), track(inspect)).size
    for group in [calibrate, inspect]:
        assert (group + 19 < offsets[track(group) + 1]).all()
    return calibrate.reshape(8, 128), inspect.reshape(3, 128)


def fingerprint(m):
    return model_digest(m, {k.split(".")[0] for k in m.state_dict()})


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    folder = args.data / args.shift
    data, info = load_and_check(folder, args.shift)
    snap = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if "model" in snap:
        # Snapshots saved by --keep-epochs include their data identity.
        assert snap["data"] in (info["data_sha256"] + "-recompute", info["data_sha256"] + "-direct")
        params, epoch = snap["model"], int(snap["epoch"])
    else:
        # The final evaluation checkpoint is a plain state dict. Bind it to
        # the matching evaluation record before assigning an epoch or dataset.
        record = json.loads((folder / "reference.json").read_text(encoding="utf8"))
        with args.checkpoint.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if (
            record["shift"] != args.shift
            or record["collection"] != info
            or record["model_sha256"] != actual
            or record["pretraining"]["epoch"] != 20
        ):
            raise ValueError("Checkpoint and evaluation record differ")
        params, epoch = snap, 20
    model = model_init()
    model.load_state_dict(params, strict=True)
    del params, snap
    weight = fingerprint(model)
    model.cuda().eval().requires_grad_(False)
    env = TwoRoomEnv()
    try:
        env.reset(seed=17)
        renderer = OfflineRenderer(env)
    finally:
        env.close()
    a = torch.as_tensor(data["action"], device="cuda")
    a = (a - a.mean(0)) / a.std(0)
    xy = torch.as_tensor(data["pos"], device="cuda")
    step = torch.arange(4, device="cuda") * 5
    shift = torch.arange(15, device="cuda")
    front, norm, activation, last = model.projector.net
    assert isinstance(norm, torch.nn.BatchNorm1d)

    def features(idx):
        rows = torch.as_tensor(idx, device="cuda")
        frames = renderer(xy[rows[:, None] + step].reshape(-1, 2))
        with amp():
            return model.encoder(normalize(frames)).last_hidden_state[:, 0]

    def moments(x):
        variance, center = torch.var_mean(x.double(), dim=0, correction=0)
        return center.float(), variance.float()

    calibration, inspect = partitions(data["offsets"])
    bank = []
    for idx in calibration:
        pixels = features(idx)
        with amp():
            bank.append(front(pixels))
    center, var = moments(torch.cat(bank))
    del bank
    report = []
    for i, idx in enumerate(inspect):
        pix = features(idx)
        batch = torch.as_tensor(idx, device="cuda")
        with amp():
            raw = front(pix)
            controls = model.action_encoder(a[batch[:, None] + shift].view(128, 3, 10))
            reference = model.projector(pix)
            cases = {
                "stored": (norm.running_mean, norm.running_var),
                "center_only": (center, norm.running_var),
                "variance_only": (norm.running_mean, var),
                "training_only": (center, var),
                "inspection_batch": moments(raw),
            }
            for label, (mu, variance) in cases.items():
                hidden = F.batch_norm(
                    raw, mu, variance, norm.weight, norm.bias, False, 0.0, norm.eps
                )
                z = last(activation(hidden))
                if label == "stored":
                    torch.testing.assert_close(z, reference, atol=0, rtol=0)
                z = z.view(128, 4, 192)
                forecast = model.predict(z[:, :3], controls)
                loss = (forecast.float() - z[:, 1:].float()).square().mean()
                report.append(
                    dict(
                        batch=i,
                        mode=label,
                        mse=float(loss),
                        target_rms=float(z[:, 1:].float().square().mean().sqrt()),
                        forecast_rms=float(forecast.float().square().mean().sqrt()),
                    )
                )
    assert fingerprint(model) == weight
    out = dict(
        shift=args.shift,
        epoch=epoch,
        model_sha=weight,
        data_sha=info["data_sha256"],
        calibration_count=int(calibration.size),
        inspection_count=int(inspect.size),
        calibration_sha=hashlib.sha256(calibration.tobytes()).hexdigest(),
        inspection_sha=hashlib.sha256(inspect.tobytes()).hexdigest(),
        disjoint_trajectories=True,
        parameters_unchanged=True,
        rows=report,
    )
    write_json(args.out, out)
    print(
        args.shift,
        epoch,
        {m: float(np.mean([r["mse"] for r in report if r["mode"] == m])) for m in cases},
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("shift", choices=("grid", "wave"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
