#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || ! $1 =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    printf 'Usage: %s GPU_IDS [training options]\n' "$0" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="$1"
shift
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"

cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source ../longhorn-tasnet-libri-main/scripts/activate_longhorn_env.sh
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
if (( ${#gpus[@]} == 1 )); then
    exec python -u train_wsj0mix.py hparams/WSJ0Mix/S-server.yaml --device cuda:0 "$@"
fi
exec torchrun --standalone --nnodes=1 --nproc_per_node="${#gpus[@]}" \
    train_wsj0mix.py hparams/WSJ0Mix/S-server.yaml --distributed_backend nccl --device cuda:0 "$@"
