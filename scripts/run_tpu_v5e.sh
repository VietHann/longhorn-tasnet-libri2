#!/usr/bin/env bash
# Launch a TPU v5e multi-chip training job (requires real TorchTPU runtime).
set -euo pipefail
cd "$(dirname "$0")/.."

python - <<'PY'
import torch
import torch_tpu
assert torch.accelerator.is_available(), "No TPU accelerator is available"
print("TorchTPU:", torch.__version__, "devices:", torch.accelerator.device_count())
PY

# Documented TorchTPU topology discovery for native torch.distributed.
eval "$(python -m torch.tpu.distributed | sed 's/^/export /')"
: "${WORLD_SIZE:?TorchTPU did not detect WORLD_SIZE}"
if ! [[ "$WORLD_SIZE" =~ ^[0-9]+$ ]] || [[ "$WORLD_SIZE" -lt 1 ]]; then
  echo "Unexpected WORLD_SIZE=$WORLD_SIZE" >&2
  exit 1
fi
echo "Launching $WORLD_SIZE TPU workers"
exec torchrun --nproc_per_node="$WORLD_SIZE" -m tpu.train "$@"
