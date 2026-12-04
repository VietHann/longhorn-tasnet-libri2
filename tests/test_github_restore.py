import hashlib
import json
import os
import subprocess
import sys
import zipfile

import torch


def test_restore_validates_and_installs_latest_checkpoint(tmp_path):
    checkpoint = {
        "format_version": 1,
        "run_id": "ldf-a100-fp32-seed1306-v1",
        "model": {},
        "optimizer": {},
        "epoch": 4,
        "global_step": 12,
        "rng": {},
    }
    checkpoint_path = tmp_path / "latest_checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    bundle = tmp_path / "training-artifacts.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.write(checkpoint_path, "latest_checkpoint.pt")
        archive.writestr("SHA256SUMS.json", json.dumps({"latest_checkpoint.pt": digest}))

    mock_gh = tmp_path / "gh"
    mock_gh.write_text(
        "#!/bin/bash\n"
        "if [[ $1 == release && $2 == list ]]; then "
        "echo '[{\"tagName\":\"ldf-a100-fp32-seed1306-v1-test\",\"publishedAt\":\"2026-12-01\"}]'; exit 0; fi\n"
        "if [[ $1 == release && $2 == download ]]; then "
        "while [[ $# -gt 0 ]]; do if [[ $1 == --dir ]]; then shift; out=$1; fi; shift; done; "
        "cp \"$MOCK_BUNDLE\" \"$out/training-artifacts.zip\"; exit 0; fi\n"
        "exit 9\n"
    )
    mock_gh.chmod(0o755)
    restore_dir = tmp_path / "restore"
    env = os.environ | {
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "MOCK_BUNDLE": str(bundle),
    }
    subprocess.run(
        [sys.executable, "scripts/restore_github_checkpoint.py", str(restore_dir)],
        check=True,
        env=env,
    )
    actual = torch.load(restore_dir / "latest_checkpoint.pt", weights_only=False)
    assert actual["epoch"] == 4
    assert actual["global_step"] == 12

    # When local checkpoint is newer (step 20 > remote step 12), --compare-local must keep local.
    newer_local = dict(checkpoint, global_step=20)
    torch.save(newer_local, restore_dir / "latest_checkpoint.pt")
    subprocess.run(
        [sys.executable, "scripts/restore_github_checkpoint.py", str(restore_dir), "--compare-local"],
        check=True,
        env=env,
    )
    kept = torch.load(restore_dir / "latest_checkpoint.pt", weights_only=False)
    assert kept["global_step"] == 20
