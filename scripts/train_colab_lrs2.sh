#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:-/content/LRS2-2mix_audio}"
DRIVE="/content/drive/MyDrive"
ARCHIVE="${DATASET_ARCHIVE:-$DRIVE/LRS2-2mix_audio.tar}"
if [[ ! -f "$ARCHIVE" && -z "${DATASET_ARCHIVE:-}" ]]; then ARCHIVE="$DRIVE/Datasets/LRS2-2mix_audio.tar"; fi
export GITHUB_REPOSITORY=VietHann/longhorn-tasnet-libri2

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

PYTHON="${VENV_DIR:-$PWD/.venv}/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "Environment missing; run ./setup_colab.sh first" >&2
    exit 1
fi
if ! "$PYTHON" scripts/audit_lrs2_dataset.py "$DATA_ROOT" --sample-rate 16000; then
    if [[ ! -f "$ARCHIVE" ]]; then
        echo "Dataset is incomplete and archive is unavailable: $DATA_ROOT" >&2
        exit 1
    fi
    echo "Dataset audit failed; extracting archive to repair missing/corrupt files" >&2
    tar -xf "$ARCHIVE" -C /content/
    "$PYTHON" scripts/audit_lrs2_dataset.py "$DATA_ROOT" --sample-rate 16000
fi

export CUDA_HOME="${CUDA_HOME:-/content/cuda-12.4}"
export PATH="$CUDA_HOME/bin:$PATH"
export LONGHORN_SCAN_BACKEND=cuda
"$PYTHON" -m scripts.verify_cuda_scan
CHECKPOINT_DIR="/content/drive/MyDrive/Longhorn-TasNet-LDF/results/LRS/LRS2-S-LDF-16k/1306/colab-checkpoints"
if [[ -f "$CHECKPOINT_DIR/latest_checkpoint.pt" ]]; then
    if ! "$PYTHON" -c 'import sys; from utils.training_checkpoint import load_checkpoint; s=load_checkpoint(sys.argv[1]); assert s.get("run_id")=="lrs2-s-ldf-16k-seed1306" and all(k in s for k in ("model","optimizer","epoch","global_step","rng"))' "$CHECKPOINT_DIR/latest_checkpoint.pt"; then
        echo "Drive latest checkpoint is invalid; attempting GitHub Release restore" >&2
        if gh auth status >/dev/null 2>&1; then
            "$PYTHON" scripts/restore_github_checkpoint.py "$CHECKPOINT_DIR"
        else
            echo "No GitHub auth available to recover invalid Drive checkpoint" >&2
            exit 1
        fi
    fi
elif command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
    "$PYTHON" scripts/restore_github_checkpoint.py "$CHECKPOINT_DIR" || status=$?
    if [[ ${status:-0} -eq 2 ]]; then
        if [[ "${NEW_RUN:-0}" != 1 ]]; then echo "No checkpoint; set NEW_RUN=1 only for an intentional new run" >&2; exit 2; fi
    elif [[ ${status:-0} -ne 0 ]]; then
        exit "${status}"
    fi
else
    if [[ "${NEW_RUN:-0}" != 1 ]]; then echo "No checkpoint and no GitHub auth; refusing to restart" >&2; exit 2; fi
fi
exec "$PYTHON" -u train_wsj0mix.py hparams/WSJ0Mix/lrs2-S-colab-ldf.yaml --device cuda:0 --data_folder "$DATA_ROOT" "$@"
