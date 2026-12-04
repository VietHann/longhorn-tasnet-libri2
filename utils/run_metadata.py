"""Atomic run metadata, environment snapshot, and per-epoch CSV metrics helpers."""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import torch

METRICS_COLUMNS = [
    "epoch",
    "global_step",
    "lr",
    "train_loss",
    "train_si_snr",
    "train_si_snri",
    "valid_loss",
    "valid_si_snr",
    "valid_si_snri",
    "nan_ratio",
    "epoch_time_s",
    "elapsed_s",
    "peak_vram_gib",
    "gpu_name",
    "alpha",
    "timestamp",
]


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_text(path: Path | str, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_write_json(path: Path | str, payload: dict) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False) + "\n")


def git_head_sha(repo_dir: Path | str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except Exception:
        return "unknown"


def git_branch(repo_dir: Path | str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except Exception:
        return "unknown"


def compute_dataset_fingerprint(data_folder: str | Path, sample_rate: int = 16000) -> str:
    root = Path(data_folder)
    cached = root / ".dataset_fingerprint.json"
    if cached.is_file():
        try:
            data = json.loads(cached.read_text(encoding="utf-8"))
            if data.get("dataset_fingerprint"):
                return str(data["dataset_fingerprint"])
        except Exception:
            pass
    base = root / "wav16k" / "min"
    if not base.is_dir():
        return "unavailable"
    hasher = hashlib.sha256()
    for split in ("tr", "cv", "tt"):
        mix_dir = base / split / "mix"
        if not mix_dir.is_dir():
            continue
        for wav in sorted(mix_dir.glob("*.wav")):
            try:
                st = wav.stat()
                hasher.update(f"{split}/{wav.name}:{st.st_size}:{sample_rate}\n".encode("utf-8"))
            except OSError:
                continue
    return hasher.hexdigest()


def write_environment_snapshot(dirs: list[Path | str], repo_dir: Path | str) -> dict:
    import speechbrain
    import torchaudio

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cap = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
    driver = "unknown"
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip().splitlines()[0]
    except Exception:
        pass

    cuda_dir = Path(os.environ.get("LONGHORN_CUDA_DIR", "/content/longhorn_cuda"))
    payload = {
        "captured_at": utc_now_iso(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "speechbrain": speechbrain.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": gpu_name,
        "compute_capability": cap,
        "nvidia_driver": driver,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "longhorn_cuda_commit": git_head_sha(cuda_dir) if cuda_dir.is_dir() else "unknown",
        "source_commit": git_head_sha(repo_dir),
        "source_branch": git_branch(repo_dir),
    }
    for d in dirs:
        if d:
            atomic_write_json(Path(d) / "environment.json", payload)
    return payload


def copy_training_config(hparams_file: str | Path, dirs: list[Path | str]) -> str:
    src = Path(hparams_file)
    raw = src.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    for d in dirs:
        if d:
            dst = Path(d) / "training_config.yaml"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".yaml.tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, dst)
    return digest


def append_metrics_row(dirs: list[Path | str], row: dict) -> None:
    epoch_val = int(row["epoch"])
    for d in dirs:
        if not d:
            continue
        csv_path = Path(d) / "metrics.csv"
        existing = []
        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                for old in reader:
                    try:
                        if int(old["epoch"]) < epoch_val:
                            existing.append(old)
                    except (KeyError, ValueError, TypeError):
                        continue
        existing.append({k: row.get(k, "") for k in METRICS_COLUMNS})
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".metrics.", suffix=".tmp", dir=csv_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=METRICS_COLUMNS)
                writer.writeheader()
                writer.writerows(existing)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_name, csv_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)


def write_run_manifest(dirs: list[Path | str], manifest: dict) -> None:
    for d in dirs:
        if d:
            atomic_write_json(Path(d) / "run_manifest.json", manifest)
