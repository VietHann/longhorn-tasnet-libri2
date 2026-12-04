#!/usr/bin/env python3
"""Restore the newest valid checkpoint bundle from private GitHub Releases."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

MAX_ASSET_BYTES = 2_000_000_000


def run(args, *, check=True):
    return subprocess.run(args, check=check, text=True, capture_output=True, timeout=300)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: restore_github_checkpoint.py CHECKPOINT_DIR")
    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    repo = "VietHann/longhorn-tasnet-lrs2-model"
    releases = json.loads(run(["gh", "release", "list", "--repo", repo, "--limit", "1000",
                               "--json", "tagName,publishedAt"]).stdout)
    backups = sorted((item for item in releases
                      if item["tagName"].startswith("ldf-a100-fp32-seed1306-v1-")),
                     key=lambda item: item.get("publishedAt") or "", reverse=True)
    if not backups:
        print("No Colab checkpoint releases found")
        return 2
    for release in backups:
        tag = release["tagName"]
        with tempfile.TemporaryDirectory(prefix="longhorn-restore-") as temp:
            run(["gh", "release", "download", tag, "--repo", repo,
                 "--pattern", "training-artifacts.zip", "--dir", temp])
            bundle = Path(temp) / "training-artifacts.zip"
            if not bundle.is_file() or bundle.stat().st_size > MAX_ASSET_BYTES:
                print(f"Skipping invalid/oversized release {tag}", file=sys.stderr)
                continue
            try:
                with zipfile.ZipFile(bundle) as archive:
                    if archive.testzip() is not None:
                        raise ValueError("zip CRC check failed")
                    hashes = json.loads(archive.read("SHA256SUMS.json"))
                    for name, expected in hashes.items():
                        digest_obj = hashlib.sha256()
                        with archive.open(name) as member:
                            for block in iter(lambda: member.read(8 * 1024 * 1024), b""):
                                digest_obj.update(block)
                        digest = digest_obj.hexdigest()
                        if digest != expected:
                            raise ValueError(f"SHA-256 mismatch for {name}")
                    if "latest_checkpoint.pt" not in hashes:
                        raise ValueError("latest checkpoint absent")
                    candidate = Path(temp) / "latest_checkpoint.pt"
                    with archive.open("latest_checkpoint.pt") as member, open(candidate, "wb") as dest:
                        shutil.copyfileobj(member, dest, length=8 * 1024 * 1024)
                        dest.flush()
                        os.fsync(dest.fileno())
                    checkpoint = torch.load(candidate, map_location="cpu",
                                             weights_only=False, mmap=True)
                    required = {"format_version", "model", "optimizer", "epoch", "global_step", "rng"}
                    if checkpoint.get("format_version") != 1 or checkpoint.get("run_id") != "ldf-a100-fp32-seed1306-v1" or not required.issubset(checkpoint):
                        raise ValueError("unsupported or incomplete full-state checkpoint")
                    for name in hashes:
                        if name == "SHA256SUMS.json":
                            continue
                        if Path(name).name != name or name.startswith("."):
                            raise ValueError(f"unsafe asset name: {name}")
                        target = (output.parent if name in ("alpha_history.txt", "alpha_history.csv", "train_log.txt") else output) / name
                        temporary = target.with_suffix(target.suffix + ".restore.tmp")
                        with archive.open(name) as member, open(temporary, "wb") as stream:
                            shutil.copyfileobj(member, stream, length=8 * 1024 * 1024)
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(temporary, target)
                print(f"Restored latest checkpoint from {tag}: epoch={checkpoint['epoch']} step={checkpoint['global_step']} sha256={sha256(output / 'latest_checkpoint.pt')}")
                return 0
            except Exception as exc:
                print(f"Skipping invalid release {tag}: {exc}", file=sys.stderr)
    raise RuntimeError("No valid checkpoint release could be restored")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"GitHub checkpoint restore failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
