#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:-/content/LRS2-2mix_audio}"
DRIVE="/content/drive/MyDrive"
ARCHIVE="${DATASET_ARCHIVE:-$DRIVE/LRS2-2mix_audio.tar}"
if [[ ! -f "$ARCHIVE" && -z "${DATASET_ARCHIVE:-}" ]]; then ARCHIVE="$DRIVE/Datasets/LRS2-2mix_audio.tar"; fi

if [[ ! -d "$DRIVE" ]] || ! mountpoint -q /content/drive; then
    echo "Mount Google Drive before training." >&2
    exit 1
fi

if [[ ! -d "$DATA_ROOT" ]] || [[ -z "$(find "$DATA_ROOT" -type f -name '*.wav' -print -quit 2>/dev/null)" ]]; then
    if [[ ! -f "$ARCHIVE" ]]; then
        echo "Dataset not found or empty: $DATA_ROOT (archive: $ARCHIVE)" >&2
        exit 1
    fi
    mkdir -p "$DATA_ROOT"
    tar -xf "$ARCHIVE" -C /content/
fi

# Resolve a nested dataset root if the archive contains an extra directory.
valid_root() {
    local split source
    for split in tr cv tt; do
        for source in mix s1 s2; do
            [[ -d "$1/wav16k/min/$split/$source" ]] || return 1
        done
    done
}
if ! valid_root "$DATA_ROOT"; then
    matches=()
    while IFS= read -r -d '' wavdir; do
        candidate="$(dirname "$wavdir")"
        if valid_root "$candidate"; then matches+=("$candidate"); fi
    done < <(find "$DATA_ROOT" -type d -name wav16k -print0)
    if [[ ${#matches[@]} -ne 1 ]]; then
        echo "Expected one LRS2 root containing wav16k/min/{tr,cv,tt}/{mix,s1,s2}. Set DATA_ROOT to the correct root." >&2
        exit 1
    fi
    DATA_ROOT="${matches[0]}"
fi

PYTHON="${VENV_DIR:-/content/.venv-longhorn}/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "Environment missing; run ./setup_colab.sh first" >&2
    exit 1
fi
if ! "$PYTHON" scripts/audit_lrs2_dataset.py "$DATA_ROOT" --sample-rate 16000 --fingerprint-out "$DATA_ROOT/.dataset_fingerprint.json"; then
    if [[ ! -f "$ARCHIVE" ]]; then
        echo "Dataset is incomplete and archive is unavailable: $DATA_ROOT" >&2
        exit 1
    fi
    echo "Dataset audit failed; extracting archive to repair missing/corrupt files" >&2
    tar -xf "$ARCHIVE" -C /content/
    "$PYTHON" scripts/audit_lrs2_dataset.py "$DATA_ROOT" --sample-rate 16000 --fingerprint-out "$DATA_ROOT/.dataset_fingerprint.json"
fi

export CUDA_HOME="${CUDA_HOME:-/content/cuda-12.4}"
export PATH="$CUDA_HOME/bin:$PATH"
export LONGHORN_SCAN_BACKEND=cuda
"$PYTHON" -m scripts.verify_cuda_scan
CHECKPOINT_DIR="/content/drive/MyDrive/Longhorn-LRS2/ldf/runs/ldf-a100-fp32-seed1306-v1/colab-checkpoints"
export GITHUB_REPOSITORY=VietHann/longhorn-tasnet-lrs2-model
command -v gh >/dev/null && gh auth status || { echo "GitHub authentication required" >&2; exit 1; }
if [[ "${NEW_RUN:-0}" == 1 ]]; then
    if [[ -d "$(dirname "$CHECKPOINT_DIR")" ]]; then
        echo "Run output already exists; use resume, not NEW_RUN" >&2; exit 1
    fi
    tags="$(gh release list --repo "$GITHUB_REPOSITORY" --limit 1000 --json tagName --jq '.[].tagName')"
    if grep -q '^ldf-a100-fp32-seed1306-v1-' <<< "$tags"; then
        echo "Existing GitHub run; use resume" >&2; exit 1
    fi
else
    "$PYTHON" scripts/restore_github_checkpoint.py "$CHECKPOINT_DIR" --compare-local
fi
if [[ "${NEW_RUN:-0}" != 1 ]]; then
    "$PYTHON" -c 'import hashlib,sys; from utils.training_checkpoint import load_checkpoint; s=load_checkpoint(sys.argv[1]); assert s["run_id"]=="ldf-a100-fp32-seed1306-v1" and s["precision"]=="fp32" and s["config_sha256"]==hashlib.sha256(open("hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml","rb").read()).hexdigest()' "$CHECKPOINT_DIR/latest_checkpoint.pt"
fi
if [[ $# -ne 0 ]]; then echo "A100 comparison configuration is fixed; no launcher overrides" >&2; exit 1; fi
exec "$PYTHON" -u train_wsj0mix.py hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml --device cuda:0 --data_folder "$DATA_ROOT"
