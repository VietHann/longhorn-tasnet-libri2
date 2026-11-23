# Longhorn-TasNet for LibriMix and LRS2

Speech separation with a bidirectional Longhorn selective-state-space mask network and an encoder/decoder TasNet backbone. Based on the SpeechBrain separation recipe and the Mamba-TasNet research code.

## Báo cáo thay đổi sau audit (13/11/2026)

Xem [bảng so sánh trước/sau, danh sách lỗi đã sửa, kết quả CI và các điểm còn cần kiểm chứng](docs/BAO_CAO_THAY_DOI_SAU_AUDIT_2026-11-13.md).

## Environment

Recommended: Linux, NVIDIA GPU, Python 3.10–3.11 and a matching PyTorch/CUDA build. Install PyTorch and torchaudio according to your CUDA version, then:

```bash
pip install -r requirements.txt
```

**Important:** `online_selective_scan_cuda` is not shipped in this repo. The compiled extension is provided in the upstream [Longhorn CUDA project](https://github.com/Cranial-XIX/longhorn_cuda) (API verified against `online_fwd`/`online_bwd`). Compilation depends on the local PyTorch, CUDA toolkit/nvcc and C++ toolchain; the procedure below is **not** a claim of compatibility with every installation.

```bash
git clone https://github.com/Cranial-XIX/longhorn_cuda.git
cd longhorn_cuda
git checkout 1be52220873ccc44fe84f052c150db578fcb5c33
pip install -e . --no-build-isolation
python -c 'import online_selective_scan_cuda; print("Longhorn CUDA module imported")'
cd /path/to/longhorn-tasnet-libri
python -m scripts.verify_cuda_scan
```

The last command compares FP32 forward **and gradients** against the reference and fails loudly on mismatches. Passing a smoke test does not replace full A30 training validation. The sequential PyTorch fallback avoids the largest time-state gate tensors, but remains significantly slower than a properly built CUDA kernel.

Control the scan backend with:
- `LONGHORN_SCAN_BACKEND=auto` (default): CUDA if installed; warning + slow reference fallback otherwise.
- `LONGHORN_SCAN_BACKEND=cuda`: require CUDA extension and error if unavailable; recommended for benchmark/training.
- `LONGHORN_SCAN_BACKEND=reference`: force reference for debugging.

Do **not** compare throughput numbers unless you have checked which backend was used.

## Datasets

Choose `dataset_type: librimix` or `dataset_type: lrs2` in YAML. Override `data_folder` for your machine. Do not assume that 8 kHz and 16 kHz data are interchangeable.

LibriMix format:
```
Libri2Mix/wav8k/min/{train-100,dev,test}/{mix_clean,s1,s2}/*.wav
```
The preparation module also supports `train-360`, `wav16k`, `Libri3Mix` (with `s3`), and `librimix_addnoise: true` (uses `mix_both`). The training CSV name determines which training split is selected. `skip_prep: true` assumes CSVs already exist.

LRS2 format for the legacy recipe:
```
<root>/wav16k/min/{tr,cv,tt}/{mix,s1,s2}/*.wav
```

The data preparers now validate the presence of mixture/source WAVs and generate deterministic CSV manifests. Ensure the WAV sample rates agree with `sample_rate` in YAML.


### Preflight dataset validation

Generated CSVs now record actual mixture durations rather than placeholders.
Before a long GPU run, verify sample rates, mono channels and matching sample
counts for the mixture and all source WAVs:

```bash
python -m utils.validate_manifest \
  --csv results/LibriMix/Train100-M/2406/save/libri2mix_train-100.csv \
  --sample_rate 8000 --num_speakers 2 --max_checks 100
```

Use `--max_checks 0` for a complete scan. The default checks evenly spaced
utterances, limiting file I/O during repeated experiments.

## Randomness and reproducibility

The YAML `seed` initializes model weights identically on all DDP ranks.
After model creation, training seeds Python, NumPy and torch separately for
each rank, and seeds each DataLoader worker for augmentation. This makes
same-run initialization and worker random streams consistent. It does **not**
guarantee bit-for-bit identical resumed runs; CUDA numerical kernels,
DataLoader order and RNG state still need environment-specific validation.

## Training

```bash
LONGHORN_SCAN_BACKEND=cuda python train_wsj0mix.py hparams/WSJ0Mix/mambatasnet_M-V3.yaml \
  --data_folder /datasets/LibriMix/Libri2Mix
```

For distributed training with three GPUs:

```bash
LONGHORN_SCAN_BACKEND=cuda CUDA_VISIBLE_DEVICES=0,1,2 \
  torchrun --nproc_per_node=3 --master_port=29501 train_wsj0mix.py \
  hparams/WSJ0Mix/mambatasnet_M-V3.yaml --data_folder /datasets/LibriMix/Libri2Mix
```

Hyperparameter configs are under `hparams/WSJ0Mix`; note the directory's legacy name despite containing LibriMix/LRS2 experiments. The precision field accepts `fp32`, `bf16` and `fp16`. Evaluate changing the default only after checking numerical stability.

## Experimental TPU v5e-8 training (TorchTPU)

A separate TorchTPU runner is provided **without editing the original
architecture, Longhorn equations, CUDA backend, or model hyperparameters**.
Read [the TPU v5e guide](docs/TPU_V5E.md) for installation, LibriMix layout,
single-device and 8-chip commands. The TPU path is experimental: CPU
gradient equivalence is checked, but TPU hardware execution must be
verified by a smoke test before full training.

## Evaluating

```bash
LONGHORN_SCAN_BACKEND=cuda python evaluate_checkpoint.py \
  --hparams hparams/WSJ0Mix/mambatasnet_M-V3.yaml \
  --ckpt_path results/LibriMix/Train100-M/2406/save/CKPT+... \
  --test_data results/LibriMix/Train100-M/2406/save/libri2mix_test.csv \
  --output_csv test_results.csv
```

The evaluation CSV contains positive SI-SNR/SI-SNRi and SI-SDR/SI-SDRi in dB, with PIT used to handle source order. Historical CSVs emitted by the old `train_wsj0mix.py::save_results` code may have the sign of SI-SNR/SI-SNRi inverted and should not be compared without re-evaluation.


## Offline inference (including long recordings)

Use the same YAML and compatible checkpoint that produced the model:

```bash
python separate_audio.py \
  --hparams hparams/WSJ0Mix/mambatasnet_M-V3.yaml \
  --ckpt_path results/LibriMix/Train100-M/2406/save/CKPT+... \
  --input recording.wav --output_dir separated
```

For recordings that do not fit in GPU memory, opt in to overlap-add chunks:

```bash
python separate_audio.py \
  --hparams hparams/WSJ0Mix/mambatasnet_M-V3.yaml \
  --ckpt_path results/LibriMix/Train100-M/2406/save/CKPT+... \
  --input recording.wav --chunk_seconds 10 --overlap_seconds 2
```

The chunking helper aligns speaker permutations across overlapping windows and
cross-fades estimates. It **does not guarantee** equivalence to full-context
bidirectional inference and does not make the model causal or streaming.
For a different input sample rate, use `--resample`; for multi-channel WAV
input, use `--downmix`. Both conversions are opt-in.


## Benchmarking latency and VRAM

To compare configurations on the **same hardware and CUDA backend**, run the
synthetic inference benchmark (warmup plus repeated timed runs):

```bash
python -m scripts.benchmark_inference \
  --hparams hparams/WSJ0Mix/mambatasnet_M-V3.yaml \
  --ckpt_path 'results/LibriMix/Train100-M/2406/save/CKPT+...' \
  --seconds 3 10 --batch_size 1 --warmup 1 --repeats 5 \
  --scan_backend cuda
```

Reports latency, real-time factor, aggregate RTF, peak allocated GPU MiB and
OOM by tested audio duration. It uses synthetic inputs and does **not** measure
audio quality, training throughput or multi-GPU scaling. Record the GPU model,
CUDA/PyTorch versions and model checkpoint when comparing runs.

## Tests

```bash
python -m compileall -q train_wsj0mix.py evaluate_checkpoint.py modules utils tests
python -m unittest discover -s tests -p 'test_data_preparation.py' -v
# Full model tests require torch, SpeechBrain, einops and an installed environment:
python -m unittest discover -s tests -v
```

The PyTorch scan reference is sequential, so reserve extended tests and long-file benchmarks for GPU environments. The repository does not include a compiled CUDA extension, LibriMix data or pretrained checkpoints.

## Credits

Research basis: [Mamba-TasNet / Speech Slytherin](https://arxiv.org/abs/2407.09732), [Dual-Path Mamba](https://arxiv.org/abs/2403.18257), and [Longhorn](https://github.com/Cranial-XIX/longhorn). Consult the original research repositories and license terms before distributing trained models.
