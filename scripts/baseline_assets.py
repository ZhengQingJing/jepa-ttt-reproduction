"""Install verified PPO, FOWM and Two-Room offline reference assets.

Python 3.11 standard library only. The FOWM packages contain the training
replay in exactly the order used to assign offline sampling priorities.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf8"))
URL = "https://github.com/ZhengQingJing/jepa-ttt-reproduction/releases/download/"


def check(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Unexpected length for {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def target(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name:
        raise ValueError("Invalid package path")
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise FileExistsError(f"Choose an empty directory without symbolic links: {path}")
    path.resolve().relative_to(root)
    return path


def install(name, args):
    meta = ASSETS[name]
    root = args.out.resolve()
    missing = {}
    for key, item in meta["entries"].items():
        p = target(root, key)
        if p.exists():
            check(p, item)
        else:
            missing[key] = item
    if not missing:
        print(f"{name}: all {len(meta['entries'])} files match")
        return
    if args.check:
        raise FileNotFoundError(", ".join(sorted(missing)))
    root.mkdir(exist_ok=True, parents=True)
    size = sum(x["bytes"] for x in missing.values()) + (0 if args.archives else meta["bytes"])
    if shutil.disk_usage(root).free < size:
        raise OSError(f"Need at least {size:,} bytes for {name}")
    print(f"{name}: installing {len(missing)} files", flush=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        temp = Path(tmp)
        filename = name + ".zip"
        if args.archives:
            archive = args.archives / filename
        else:
            archive = temp / filename
            release = meta.get("release", "v1.3.0")
            with (
                urllib.request.urlopen(f"{URL}{release}/{filename}", timeout=180) as src,
                archive.open("xb") as f,
            ):
                shutil.copyfileobj(src, f, 1024 * 1024)
        check(archive, meta)
        with zipfile.ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(meta["entries"]):
                raise ValueError("Archive entries differ from the repository manifest")
            for key, item in missing.items():
                if z.getinfo(key).file_size != item["bytes"]:
                    raise ValueError(f"Unexpected size for {key}")
                staged = target(temp, key)
                staged.parent.mkdir(exist_ok=True, parents=True)
                with z.open(key) as src, staged.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                check(staged, item)
        for key in missing:
            dst = target(root, key)
            dst.parent.mkdir(exist_ok=True, parents=True)
            if dst.exists():
                check(dst, missing[key])
                continue
            (temp / key).rename(dst)
    print(f"{name}: verified under {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "packs", choices=sorted(ASSETS), nargs="+", help="Install only the requested packs"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs/baselines")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--archives", type=Path, help="Use the local ZIP files in this folder")
    modes.add_argument(
        "--check", action="store_true", help="Verify installed files without downloading"
    )
    args = parser.parse_args()
    for name in dict.fromkeys(args.packs):
        install(name, args)
