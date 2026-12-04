#!/usr/bin/env python3
"""Restore the newest valid checkpoint bundle from private GitHub Releases."""
import argparse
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
RUN_ID = "ldf-a100-fp32-seed1306-v1"
REQUIRED_KEYS = {"format_version", "model", "optimizer", "epoch", "global_step", "rng"}


def run(args, *, check=True):
    return subprocess.run(args, check=check, text=True, capture_output=True, timeout=300)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_local_checkpoint(ckpt_path: Path):
    if not ckpt_path.is_file():
        return None
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    except Exception as exc:
        print(f"Local checkpoint unreadable ({ckpt_path}): {exc}", file=sys.stderr)
        return None
    if ckpt.get("format_version") != 1 or ckpt.get("run_id") != RUN_ID or not REQUIRED_KEYS.issubset(ckpt):
        print(f"Local checkpoint incompatible/incomplete ({ckpt_path})", file=sys.stderr)
        return None
    return int(ckpt.get("global_step", 0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir")
    parser.add_argument("--compare-local", action="store_true")
    args = parser.parse_args()

    output = Path(args.checkpoint_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    local_step = inspect_local_checkpoint(output / "latest_checkpoint.pt") if args.compare_local else None

    repo = os.environ.get("GITHUB_REPOSITORY", "VietHann/longhorn-tasnet-lrs2-model")
    releases = json.loads(run(["gh", "release", "list", "--repo", repo, "--limit", "1000",
                               "--json", "tagName,publishedAt"]).stdout)
    backups = sorted(
        (item for item in releases if item["tagName"].startswith(f"{RUN_ID}-")),
        key=lambda item: item.get("publishedAt") or "",
        reverse=True,
    )
    if not backups:
        if local_step is not None:
            print(f"No GitHub releases found; keeping valid local checkpoint (step={local_step})")
            return 0
        print("No Colab checkpoint releases found")
        return 2

    for release in backups:
        tag = release["tagName"]
        with tempfile.TemporaryDirectory(prefix="longhorn-restore-") as temp:
            if args.compare_local and local_step is not None:
                meta = run(["gh", "release", "download", tag, "--repo", repo,
                            "--pattern", "run_manifest.json", "--dir", temp], check=False)
                manifest_file = Path(temp) / "run_manifest.json"
                if meta.returncode == 0 and manifest_file.is_file():
                    try:
                        gh_step = int(json.loads(manifest_file.read_text(encoding="utf-8")).get("global_step", -1))
                        if gh_step <= local_step:
                            print(f"Local checkpoint is newer or equal (local_step={local_step} >= github_step={gh_step}); keeping local")
                            return 0
                    except Exception:
                        pass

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
                        if digest_obj.hexdigest() != expected:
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
                    if checkpoint.get("format_version") != 1 or checkpoint.get("run_id") != RUN_ID or not REQUIRED_KEYS.issubset(checkpoint):
                        raise ValueError("unsupported or incomplete full-state checkpoint")
                    gh_step = int(checkpoint.get("global_step", 0))
                    if local_step is not None and gh_step <= local_step:
                        print(f"Local checkpoint is newer or equal (local_step={local_step} >= github_step={gh_step}); keeping local")
                        return 0
                    parent_only = {"alpha_history.txt", "alpha_history.csv", "alpha_checkpoints.csv", "alpha_history.png", "train_log.txt"}
                    both_dirs = {"run_manifest.json", "metrics.csv", "environment.json", "training_config.yaml", "evaluation_results.csv", "test_results.csv"}
                    for name in hashes:
                        if name == "SHA256SUMS.json":
                            continue
                        if Path(name).name != name or name.startswith("."):
                            raise ValueError(f"unsafe asset name: {name}")
                        if name in parent_only:
                            targets = [output.parent / name]
                        elif name in both_dirs:
                            targets = [output / name, output.parent / name]
                        else:
                            targets = [output / name]
                        for target in targets:
                            target.parent.mkdir(parents=True, exist_ok=True)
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
    if local_step is not None:
        print(f"No newer valid GitHub release found; keeping local checkpoint (step={local_step})")
        return 0
    raise RuntimeError("No valid checkpoint release could be restored")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"GitHub checkpoint restore failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
