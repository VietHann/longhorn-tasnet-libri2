#!/usr/bin/env python3
"""Upload changed training artifacts as immutable GitHub Releases."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

MAX_ASSET_BYTES = 2_000_000_000  # GitHub release asset hard limit.
RUN_ID = "ldf-a100-fp32-seed1306-v1"
YAML_REL = "hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(args, *, check=True, timeout=300, retries=3):
    last_error = None
    for attempt in range(retries):
        try:
            return subprocess.run(
                args, check=check, text=True, capture_output=True, timeout=timeout
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_error = exc
            if not check or attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 8))
    raise last_error


def main():
    artifact_dir = Path(sys.argv[1]).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    lock_stream = open(artifact_dir / ".github_backup.lock", "w", encoding="utf-8")
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Backup worker already active; coalescing this request")
        return 0

    repo = os.environ.get("GITHUB_REPOSITORY", "VietHann/longhorn-tasnet-lrs2-model")
    keep = max(1, int(os.environ.get("GITHUB_BACKUP_RELEASES_TO_KEEP", "10")))
    state_path = artifact_dir / ".github_backup_state.json"
    names = (
        "latest_checkpoint.pt",
        "best_checkpoint.pt",
        "best_model.pt",
        "final_checkpoint.pt",
        "final_model.pt",
        "best_metric.json",
        "run_manifest.json",
        "metrics.csv",
        "environment.json",
        "training_config.yaml",
        "evaluation_results.csv",
        "test_results.csv",
    )
    files = {name: artifact_dir / name for name in names if (artifact_dir / name).is_file()}
    adjacent = {
        "train_log.txt": artifact_dir.parent / "train_log.txt",
        "alpha_history.txt": artifact_dir.parent / "alpha_history.txt",
        "alpha_history.csv": artifact_dir.parent / "alpha_history.csv",
        "alpha_checkpoints.csv": artifact_dir.parent / "alpha_checkpoints.csv",
        "alpha_history.png": artifact_dir.parent / "alpha_history.png",
        "lrs2-S-a100-ldf.yaml": Path(__file__).resolve().parents[1] / YAML_REL,
    }
    for name, path in adjacent.items():
        if path.is_file() and name not in files:
            files[name] = path

    if not files:
        print("No backup artifacts found")
        return 0
    for path in files.values():
        if path.stat().st_size > MAX_ASSET_BYTES:
            raise RuntimeError(f"GitHub release asset exceeds 2GB: {path}")

    hashes = {name: sha256(path) for name, path in files.items()}
    try:
        old_state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old_state = {}
    if hashes == old_state.get("hashes"):
        print("Artifacts unchanged; upload skipped")
        return 0

    dry_run = os.environ.get("GITHUB_BACKUP_DRY_RUN") == "1"
    if not dry_run:
        run(["gh", "auth", "status"])

    manifest_info = {}
    if "run_manifest.json" in files:
        try:
            manifest_info = json.loads(files["run_manifest.json"].read_text(encoding="utf-8"))
        except Exception:
            manifest_info = {}

    with tempfile.TemporaryDirectory(prefix="longhorn-release-") as temp:
        temp_dir = Path(temp)
        bundle = temp_dir / "training-artifacts.zip"
        sums_path = temp_dir / "SHA256SUMS.json"
        sums_path.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
        with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, path in files.items():
                archive.write(path, arcname=name)
            archive.write(sums_path, arcname="SHA256SUMS.json")
        if bundle.stat().st_size > MAX_ASSET_BYTES:
            raise RuntimeError("Combined release archive exceeds GitHub's 2GB asset limit")

        with zipfile.ZipFile(bundle) as archive:
            for name, expected in hashes.items():
                digest = hashlib.sha256()
                with archive.open(name) as member:
                    for block in iter(lambda: member.read(8 * 1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != expected:
                    raise RuntimeError("Artifact changed during staging; retry on next backup")
            if archive.testzip() is not None:
                raise RuntimeError("Staged artifact archive failed CRC verification")

        bundle_hash = sha256(bundle)
        if dry_run:
            print(f"DRY RUN PASS: {len(files)} artifacts; archive_sha256={bundle_hash}; bytes={bundle.stat().st_size}")
            return 0

        sidecar_names = (
            "run_manifest.json",
            "metrics.csv",
            "best_metric.json",
            "environment.json",
            "alpha_history.csv",
            "alpha_history.png",
            "evaluation_results.csv",
        )
        assets_to_upload = [bundle, sums_path] + [
            files[name] for name in sidecar_names if name in files
        ]
        expected_sizes = {p.name: p.stat().st_size for p in assets_to_upload}

        tag = f"{RUN_ID}-{bundle_hash[:20]}"
        notes = (
            f"Run ID: {RUN_ID}\n"
            f"Epoch: {manifest_info.get('current_epoch', 'unknown')}/{manifest_info.get('total_epochs', 200)}\n"
            f"Global step: {manifest_info.get('global_step', 'unknown')}\n"
            f"Best valid SI-SNR: {manifest_info.get('best_valid_si_snr', 'unknown')}\n"
            f"Alpha: {manifest_info.get('alpha', 'unknown')}\n"
            f"Archive SHA-256: {bundle_hash}\n"
            f"Includes SHA256SUMS.json."
        )
        existing = run(["gh", "release", "view", tag, "--repo", repo, "--json", "assets"], check=False)
        if existing.returncode == 0:
            assets = json.loads(existing.stdout).get("assets", [])
            actual_map = {a.get("name"): a.get("size") for a in assets}
            if actual_map.get(bundle.name) != expected_sizes[bundle.name]:
                raise RuntimeError("Existing matching release has missing/mismatched asset")
        else:
            run([
                "gh", "release", "create", tag, *[str(p) for p in assets_to_upload],
                "--repo", repo,
                "--target", "main",
                "--title", f"Colab LDF training backup {tag}",
                "--notes", notes,
            ])
            view = run(["gh", "release", "view", tag, "--repo", repo, "--json", "assets"]).stdout
            assets = json.loads(view).get("assets", [])
            actual_map = {a.get("name"): a.get("size") for a in assets}
            for asset_name, expected_size in expected_sizes.items():
                if actual_map.get(asset_name) != expected_size:
                    raise RuntimeError(f"Release asset verification failed for {asset_name}")

    if "best_model.pt" in files and hashes.get("best_model.pt") != old_state.get("best_model_sha256"):
        best_release_tag = tag
        best_model_sha = hashes["best_model.pt"]
    else:
        best_release_tag = old_state.get("best_release_tag")
        best_model_sha = old_state.get("best_model_sha256")
    final_release_tag = tag if "final_model.pt" in files else old_state.get("final_release_tag")
    protected = {t for t in (tag, best_release_tag, final_release_tag) if t}

    state = {
        "hashes": hashes,
        "release_tag": tag,
        "bundle_sha256": bundle_hash,
        "best_release_tag": best_release_tag,
        "best_model_sha256": best_model_sha,
        "final_release_tag": final_release_tag,
        "pinned_tags": sorted(protected),
    }
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)

    releases = json.loads(run(["gh", "release", "list", "--repo", repo, "--limit", "1000",
                               "--json", "tagName,publishedAt"]).stdout)
    backup_releases = sorted(
        (item for item in releases if item["tagName"].startswith(f"{RUN_ID}-")),
        key=lambda item: item.get("publishedAt") or "",
        reverse=True,
    )
    for item in backup_releases[keep:]:
        stale = item["tagName"]
        if stale in protected:
            continue
        run(["gh", "release", "delete", stale, "--repo", repo, "--yes"], check=False)
    print(f"Uploaded {len(files)} artifacts to release {tag}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"GitHub backup failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
