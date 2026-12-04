#!/usr/bin/env python3
"""Upload changed training artifacts as immutable GitHub Releases."""
import hashlib
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

MAX_ASSET_BYTES = 2_000_000_000  # GitHub release asset hard limit.


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(args, *, check=True, timeout=300, retries=3):
    last_error = None
    for attempt in range(retries):
        try:
            return subprocess.run(args, check=check, text=True,
                                  capture_output=True, timeout=timeout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_error = exc
            if not check or attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 8))
    raise last_error


def main():
    artifact_dir = Path(sys.argv[1]).resolve()
    lock_stream = open(artifact_dir / ".github_backup.lock", "w")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Backup worker already active; coalescing this request")
        return 0
    repo = "VietHann/longhorn-tasnet-lrs2-model"
    keep = max(1, int(os.environ.get("GITHUB_BACKUP_RELEASES_TO_KEEP", "10")))
    state_path = artifact_dir / ".github_backup_state.json"
    names = ("latest_checkpoint.pt", "best_checkpoint.pt", "best_model.pt",
             "final_checkpoint.pt", "final_model.pt", "best_metric.json")
    files = {name: artifact_dir / name for name in names if (artifact_dir / name).is_file()}
    adjacent = {
        "train_log.txt": artifact_dir.parent / "train_log.txt",
        "alpha_history.txt": artifact_dir.parent / "alpha_history.txt",
        "alpha_history.csv": artifact_dir.parent / "alpha_history.csv",
        "lrs2-S-a100-ldf.yaml": Path(__file__).resolve().parents[1] / "hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml",
    }
    files.update({name: path for name, path in adjacent.items() if path.is_file()})
    if not files:
        print("No backup artifacts found")
        return 0
    for path in files.values():
        if path.stat().st_size > MAX_ASSET_BYTES:
            raise RuntimeError(f"GitHub release asset exceeds 2GB: {path}")
    hashes = {name: sha256(path) for name, path in files.items()}
    try:
        old_state = json.loads(state_path.read_text())
    except (OSError, ValueError):
        old_state = {}
    if hashes == old_state.get("hashes"):
        print("Artifacts unchanged; upload skipped")
        return 0

    dry_run = os.environ.get("GITHUB_BACKUP_DRY_RUN") == "1"
    if not dry_run:
        run(["gh", "auth", "status"])
    with tempfile.TemporaryDirectory(prefix="longhorn-release-") as temp:
        bundle = Path(temp) / "training-artifacts.zip"
        with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, path in files.items():
                archive.write(path, arcname=name)
            archive.writestr("SHA256SUMS.json", json.dumps(hashes, indent=2) + "\n")
        if bundle.stat().st_size > MAX_ASSET_BYTES:
            raise RuntimeError("Combined release archive exceeds GitHub's 2GB asset limit")
        # Reject files changed during bundle staging.
        with zipfile.ZipFile(bundle) as archive:
            for name, expected in hashes.items():
                digest = hashlib.sha256()
                with archive.open(name) as member:
                    for block in iter(lambda: member.read(8 * 1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != expected:
                    raise RuntimeError("Artifact changed during staging; retry on next backup")
        # Verify the staged bundle before handing it to gh.
        with zipfile.ZipFile(bundle) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Staged artifact archive failed CRC verification")
        bundle_hash = sha256(bundle)
        if dry_run:
            print(f"DRY RUN PASS: {len(files)} artifacts; archive_sha256={bundle_hash}; bytes={bundle.stat().st_size}")
            return 0
        # Recover idempotently after a worker crash that happened after upload
        # but before updating the Drive-side state file.
        tag = f"ldf-a100-fp32-seed1306-v1-{bundle_hash[:20]}"
        existing = run(["gh", "release", "view", tag, "--repo", repo,
                        "--json", "assets"], check=False)
        if existing.returncode == 0:
            assets = json.loads(existing.stdout).get("assets", [])
            if not any(a.get("name") == bundle.name and a.get("size") == bundle.stat().st_size for a in assets):
                raise RuntimeError("Existing matching release has missing/mismatched asset")
        else:
            run(["gh", "release", "create", tag, str(bundle),
                 "--repo", repo, "--target", "main", "--title", f"Colab LDF training backup {tag}",
                 "--notes", f"SHA-256: {bundle_hash}\nIncludes SHA256SUMS.json."])
            view = run(["gh", "release", "view", tag, "--repo", repo,
                        "--json", "assets"]).stdout
            assets = json.loads(view).get("assets", [])
            if not any(a.get("name") == bundle.name and a.get("size") == bundle.stat().st_size for a in assets):
                raise RuntimeError("Release asset verification failed (name/size mismatch)")

    state = {"hashes": hashes, "release_tag": tag, "bundle_sha256": bundle_hash}
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(tmp, state_path)

    releases = json.loads(run(["gh", "release", "list", "--repo", repo, "--limit", "1000",
                               "--json", "tagName,publishedAt"]).stdout)
    backup_releases = sorted(
        (item for item in releases if item["tagName"].startswith("ldf-a100-fp32-seed1306-v1-")),
        key=lambda item: item.get("publishedAt") or "", reverse=True,
    )
    for item in backup_releases[keep:]:
        stale = item["tagName"]
        run(["gh", "release", "delete", stale, "--repo", repo, "--yes"], check=False)
        # Leave release tags intact; never delete another repository tag.
    print(f"Uploaded {len(files)} artifacts to release {tag}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"GitHub backup failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
