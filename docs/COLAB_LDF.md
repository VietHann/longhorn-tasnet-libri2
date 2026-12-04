# Longhorn-TasNet S LDF — Colab LRS2

Base server-libri2mix-s-ldf @ 950f8035761d41da5f3f6ad30b98649adc87194a. Infrastructure adapted from VietHann/longhorn-tasnet-libri @ 692c05623aa41e93c1a227289fb30b0743920e6f. LDF model and alpha logging retained.

## Configuration
LRS2 16 kHz, 2 speakers, 200 epochs, batch 1, full audio, no dynamic mixing. FP32, seed 1306, Adam LR 1e-4, warmup 13900, 16 blocks, scalar gate true as server. FP16 is experimental. Compare same WAVs before changing precision. Do not reuse LibriMix or baseline checkpoints.

## Setup (new session only if Colab permits)
Laptop:
```bash
colab sessions
colab usage
colab new -s longhorn-ldf --gpu T4
colab drivemount -s longhorn-ldf
colab ssh -s longhorn-ldf
```
Do not stop/restart existing longhorn session. Both consume CU. New runtime:
```bash
cd /content
gh auth status || gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
git clone --single-branch -b colab-lrs2-s-ldf https://github.com/VietHann/longhorn-tasnet-libri2.git
cd longhorn-tasnet-libri2
bash setup_colab.sh
```
Setup T4/SM75, torch 2.6.0+cu124 and CUDA toolkit 12.4 copied from baseline, not validated here on LDF GPU. Verify CUDA scan, run tests and smoke test. TAR in MyDrive or MyDrive/Datasets. Benchmark after extraction:
```bash
.venv/bin/python scripts/benchmark_colab_training.py --steps 10 --precision fp32
.venv/bin/python scripts/benchmark_colab_training.py --steps 10 --precision fp16
```
First run after preflight:
```bash
NEW_RUN=1 bash scripts/train_colab_lrs2.sh
```
Resume:
```bash
bash scripts/train_colab_lrs2.sh
```
Drive checkpoint root: /content/drive/MyDrive/Longhorn-TasNet-LDF/results/LRS/LRS2-S-LDF-16k/1306/colab-checkpoints. Separate from baseline. Backup worker targets private repo longhorn-tasnet-libri2, prefix colab-ldf-backup-, retains 10 releases. Latest, best, final, log, config and alpha history. Runtime uploads directly; not Actions GPU training. Mid-epoch resume replays current epoch (no loader cursor). Restore prefers valid Drive state, otherwise newest published valid release; not a global-step comparison across stores. Only trusted private checkpoints may be loaded. Run ID and precision checked. Never run two writers for same run.
## Verification status
Port prepared via source review only; no LDF GPU benchmark, smoke or live release upload yet. Run CPU tests, CUDA parity, actual FP32/FP16 forward/backward, checkpoint restore and small backup before research training. Branch existence does not establish runtime success.
