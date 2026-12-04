#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

ENV_DIR="${VENV_DIR:-/content/.venv-longhorn}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
CUDA_ROOT="${CUDA_ROOT:-/content/cuda-12.4}"
CUDA_RUNFILE="${CUDA_RUNFILE:-/content/cuda_12.4.1_linux.run}"
KERNEL_DIR="${LONGHORN_CUDA_DIR:-/content/longhorn_cuda}"

command -v nvidia-smi >/dev/null || { echo 'Colab GPU runtime required' >&2; exit 1; }
command -v git >/dev/null
nvidia-smi

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  "$PYTHON_BIN" -m pip install virtualenv
  "$PYTHON_BIN" -m virtualenv --system-site-packages --python "$PYTHON_BIN" "$ENV_DIR"
fi

# CUDA 12.4 wheels are the validated pair for SpeechBrain 1.0 and Longhorn.
"$ENV_DIR/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0
"$ENV_DIR/bin/python" -m pip install --no-deps -r requirements.txt
"$ENV_DIR/bin/python" -m pip install 'ruamel.yaml>=0.17.28,<0.19.0' sentencepiece huggingface-hub

if [[ ! -x "$CUDA_ROOT/bin/nvcc" ]] || ! "$CUDA_ROOT/bin/nvcc" --version | grep -q 'release 12\.4'; then
  if [[ ! -x "$CUDA_ROOT/bin/nvcc" ]]; then
    if [[ ! -f "$CUDA_RUNFILE" ]]; then
      curl -fL --retry 3 -o "$CUDA_RUNFILE" \
        https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/cuda_12.4.1_550.54.15_linux.run
    fi
    sh "$CUDA_RUNFILE" --silent --toolkit --toolkitpath="$CUDA_ROOT" --no-opengl-libs --override
  fi
fi
export CUDA_HOME="$CUDA_ROOT"
export PATH="$CUDA_ROOT/bin:$PATH"
export LONGHORN_CUDA_ARCHS="${LONGHORN_CUDA_ARCHS:-80}"

if [[ ! -d "$KERNEL_DIR/.git" ]]; then
  git clone https://github.com/Cranial-XIX/longhorn_cuda.git "$KERNEL_DIR"
fi
git -C "$KERNEL_DIR" checkout 1be52220873ccc44fe84f052c150db578fcb5c33
"$ENV_DIR/bin/python" scripts/build_longhorn_scan.py "$KERNEL_DIR"

"$ENV_DIR/bin/python" - <<'PY'
import torch, torchaudio, speechbrain
assert torch.__version__.startswith('2.6.0') and torch.version.cuda == '12.4'
assert torchaudio.__version__.startswith('2.6.0')
assert torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (8, 0)
print('torch', torch.__version__, 'torchaudio', torchaudio.__version__)
print('speechbrain', speechbrain.__version__, 'GPU', torch.cuda.get_device_name(0))
PY
LONGHORN_SCAN_BACKEND=cuda "$ENV_DIR/bin/python" -m scripts.verify_cuda_scan
