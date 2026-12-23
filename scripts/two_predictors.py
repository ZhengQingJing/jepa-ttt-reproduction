"""Download and verify the six Two-Room predictors from deployment episode 500."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/download/v1.2.0/two-room-predictors.tar.gz"
SHA = "938ea4973b4abfe3da0121ba9790467ee362582142736ebfca5e42f0a012abc3"
PREFIX = "runs/reference/two/"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(archive, temp):
    if sha(archive) != SHA:
        raise ValueError("Two-Room predictor archive checksum mismatch")
    allowed = {f"{h}/run{s}/predictor.pt" for h in ("grid", "wave") for s in range(3)}
    pending = allowed | {"predictors.json", "SHA256SUMS"}
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            name = member.name.removeprefix(PREFIX)
            if member.name != PREFIX + name or name not in pending or not member.isfile():
                raise ValueError("Unexpected archive entry")
            pending.remove(name)
            path = temp / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, path.open("xb") as out:
                shutil.copyfileobj(src, out)
    if pending:
        raise ValueError("Archive is incomplete")
    entries = json.loads((temp / "predictors.json").read_text())
    if len(entries) != 6:
        raise ValueError("Six predictors expected")
    for row in entries:
        name = row["file"].removeprefix(PREFIX)
        shift, seed = row["shift"], row["run"]
        if name not in allowed or name != f"{shift}/run{seed}/predictor.pt":
            raise ValueError("Unexpected deployment identity")
        allowed.remove(name)
        anchor = ROOT / "results" / f"two-room-{shift}" / f"run{seed}" / "ttt.json"
        expected = json.loads(anchor.read_text())["last_predictor_sha"]
        if (
            row["episode"] != 500
            or sha(temp / name) != row["sha256"]
            or row["predictor_sha"] != expected
        ):
            raise ValueError(f"Inconsistent predictor for {name}")


def install(args):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        archive = args.archive
        if archive is None:
            archive = root / "predictors.tar.gz"
            with (
                urllib.request.urlopen(SOURCE, timeout=120) as response,
                archive.open("wb") as stream,
            ):
                shutil.copyfileobj(response, stream)
        unpack(archive, root / "data")
        names = sorted(
            p.relative_to(root / "data") for p in (root / "data").rglob("*") if p.is_file()
        )
        for name in names:
            target = args.out / name
            if target.exists() and sha(target) != sha(root / "data" / name):
                raise FileExistsError(f"Existing file differs from the release: {target}")
        for name in names:
            source = root / "data" / name
            target = args.out / name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        print("Verified six episode-500 checkpoints under", args.out)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive", type=Path, help="Use a local release archive instead of downloading"
    )
    p.add_argument("--out", type=Path, default=ROOT / "runs/reference/two")
    install(p.parse_args())
