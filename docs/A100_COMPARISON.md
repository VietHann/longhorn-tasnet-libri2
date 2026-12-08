# A100 comparison — LDF

- Branch: `colab-a100-lrs2-s-ldf`; YAML: `hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml`.
- Run ID: `ldf-a100-fp32-seed1306-v1`.
- Target hardware: A100 SM80; shared Python environment and CUDA Toolkit 12.4; CUDA scan built and parity-checked separately in each source repository.
- Research configuration: LRS2 16 kHz; strict FP32, TF32 disabled; seed 1306; 200 epochs; batch 1; grad accumulation 2; Adam 1e-4; warmup 13,900 optimizer steps; full-length audio; `dynamic_mixing=False`; activation checkpointing disabled.
- LDF architecture: one learned scalar gate shared across all 16 blocks, initialized at alpha 0.5; `y = alpha * y_forward + (1 - alpha) * y_backward`.
- Output: `/content/drive/MyDrive/Longhorn-LRS2/ldf/runs/ldf-a100-fp32-seed1306-v1`.
- Central backup: private `VietHann/longhorn-tasnet-lrs2-model`, prefix `ldf-a100-fp32-seed1306-v1-`.
- Prepared branch commit at the beginning of the current A100 deployment: `356f73670f8f3f1d00faafe8944fef78b219d4c3`; user reference `bc56cc219aa2a1c01c7286bdcc388c8acea9f97e` is an ancestor. Record the exact checkout commit in the run manifest.

The CUDA Toolkit version is `nvcc --version`, not the CUDA compatibility number printed by `nvidia-smi`. Do not replace the Colab driver. Use the shared setup script once, then verify the extension and CUDA/reference forward/backward parity in this repo.

Before training, require full LRS2 audit, test suite, CUDA/model forward-backward, optimizer update, strict FP32 checks, scalar-gate gradient/update, alpha-history and checkpoint resume roundtrip, and same-audio benchmark for both models. Benchmark and A100 training results must be added only after they are measured. Never import a baseline, FP16, LibriMix, or other-run checkpoint. Mid-epoch resume may replay data because loader cursor state is not saved.
