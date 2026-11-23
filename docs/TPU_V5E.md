# Train Longhorn-TasNet-Libri2 on TPU v5e with TorchTPU

This is an **experimental TPU runner**, isolated from the CUDA recipe.
**No model layer, parameter, gating equation, fusion rule or loss definition
has been changed.** `train_wsj0mix.py` and every file under `modules/`
remain byte-for-byte identical to `main`. The TPU runner imports the same
YAML model objects and the same LibriMix preparation and PIT loss.

## Compatibility and status

- Target: Google Cloud TPU v5e-8 with native `torch_tpu` backend.
- Runs a distinct PyTorch DDP loop using `tpu_dist`; does not depend on
  SpeechBrain's CUDA-centric DDP wrapper.
- CUDA's custom `online_selective_scan_cuda` cannot execute on TPU.
  The isolated `tpu/scan.py` instead evaluates **the same recurrence**
  with chunked associative affine prefix scans. Mathematical results are
  equivalent; floating-point reduction order can change rounding.
- Prefix-scan CPU output and gradient equivalence are unit tested.
- **Hardware TPU execution and speed have NOT been verified** in this
  repository. In particular, check support for all SpeechBrain/torchaudio
  ops, TPU memory and TorchTPU graph compilation on your TPU image.
- `--compile-scan` is experimental. Begin without it; test correctness
  and training throughput before enabling it.

## Install on a TPU VM

Use the current official TorchTPU instructions:
https://torchtpu.readthedocs.io/en/latest/get_started_on_a_vm/

```bash
git clone -b feat/torchtpu-v5e-training-20261123 \
  https://github.com/VietHann/longhorn-tasnet-libri2.git
cd longhorn-tasnet-libri2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch_tpu
# Ensure torchaudio is compatible with the torch installed by TorchTPU.
pip install -r requirements.txt torchaudio
python -c "import torch, torch_tpu; print(torch.__version__, torch.device('tpu'))"
python -m unittest discover -s tests -p 'test_tpu_scan.py' -v
```

Never install or compile `online_selective_scan_cuda` for TPU.

## Dataset

Following the repository's `kaggle-libri2mix-setup` branch, the **Libri2Mix dataset root** is
`/kaggle/working/Libri2Mix`. This is the `data_folder` value in the YAML,
and the **default** if `--data-folder` is omitted. The model reads source
WAVs, not a CSV-only copy of the dataset. Expected layout:

```text
/kaggle/working/Libri2Mix/
  wav8k/min/
    train-100/{mix_clean,s1,s2}/*.wav
    dev/{mix_clean,s1,s2}/*.wav
    test/{mix_clean,s1,s2}/*.wav
```

Pass `--data-folder /some/other/Libri2Mix` only when data is mounted elsewhere,
such as on a Google Cloud TPU VM. **Do not** append `wav8k/min` to
`--data-folder`; the data preparer adds that suffix automatically.

The runner checks that all three splits contain mixture and speaker WAVs.
Missing directories or datasets fail early with the expected full path.

The runner calls the repository's original LibriMix CSV preparation once,
on rank zero, and writes manifests into the separate TPU output directory
(`<output-dir>/manifests/libri2mix_{train-100,dev,test}.csv`).
The Kaggle CUDA recipe instead writes manifests to
`results/LibriMix/Train100-M/2406/save/`. This is intentionally kept separate
to avoid overwriting an existing GPU experiment.
Use `--skip-prep` if those TPU manifests already exist. For `train-360`,
use the corresponding existing YAML whose `train_data` names that split.

## Single-device preflight (recommended)

```bash
python -m tpu.train \
  --data-folder /kaggle/working/Libri2Mix \
  --output-dir results/tpu-v5e/preflight \
  --smoke-test --num-workers 2
```

This performs **one training batch and one validation batch**, then writes
`last.pt` and `best.pt`. Inspect for unsupported ops, XLA compilation,
finite loss, and device utilization. It is NOT a speed benchmark.

## TPU v5e-8 distributed training

```bash
bash scripts/run_tpu_v5e.sh \
  --data-folder /kaggle/working/Libri2Mix \
  --output-dir results/tpu-v5e/run1 \
  --num-workers 2
```

The script discovers TorchTPU topology and launches one worker per TPU
device using `torchrun`. It uses the original M-V3 YAML (300 epochs,
32 bidirectional Longhorn blocks, the original scalar gate and loss).
`batch_size` remains PER DEVICE, so effective batch size with eight
devices is eight times larger than single-device by default. This can
change the optimization trajectory; compare identical effective batch
sizes or adjust learning settings deliberately for scientific comparisons.

Optional:

```bash
# Short, bounded multi-chip verification:
bash scripts/run_tpu_v5e.sh \
  --data-folder /kaggle/working/Libri2Mix \
  --output-dir results/tpu-v5e/ddp-smoke --smoke-test

# Continue a run after interruption:
bash scripts/run_tpu_v5e.sh \
  --data-folder /kaggle/working/Libri2Mix \
  --output-dir results/tpu-v5e/run1 --resume

# Only after correctness/performance comparison:
bash scripts/run_tpu_v5e.sh \
  --data-folder /kaggle/working/Libri2Mix \
  --output-dir results/tpu-v5e/compiled --compile-scan
```

## Safeguards and limitations

- The original CUDA workflow still uses `LONGHORN_SCAN_BACKEND=cuda`.
  TPU backend installation is process-local and never alters model files.
- The TPU runner only supports LibriMix with static mixing for now:
  `dynamic_mixing` and `pretrained_separator` explicitly fail rather
  than silently changing experimental conditions.
- Checkpoints are `last.pt` and `best.pt` under the **TPU output
  directory**, independent of SpeechBrain's native CUDA checkpoint layout.
  A TPU `--resume` only resumes its own checkpoints.
- The TPU runner runs the same PIT objective, aligned signal crop,
  augmentation and warmup-cosine scheduler. It fails loudly on NaN loss,
  rather than silently continuing.
- Validation saves loss per rank and reduces totals; distributed samplers
  may pad small datasets. Full eval with original SI-SNRi/SI-SDR metrics is
  still the original CUDA-side `evaluate_checkpoint.py` workflow, after
  any necessary checkpoint conversion.
- Per-step `.item()` and nonuniform audio sequence lengths can slow TPU
  execution or cause recompilation. Measure actual epoch time; theoretical
  TFLOPS and memory do not establish a speedup over T4 x2.
- Never treat a successful CPU unit test as proof of TPU compatibility.

References:
- https://torchtpu.readthedocs.io/en/latest/get_started_on_a_vm/
- https://torchtpu.readthedocs.io/en/latest/distributed_support/
- https://torchtpu.readthedocs.io/en/latest/intro_to_torchtpu/
