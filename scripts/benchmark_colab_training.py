#!/usr/bin/env python3
"""Measure SSD DataLoader and one-GPU Size-S LDF training throughput."""
import argparse
import glob
import os
import sys
import threading
import time
from pathlib import Path

import soundfile as sf
import torch
os.environ["LONGHORN_SCAN_BACKEND"] = "cuda"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch.utils.data import DataLoader, Dataset
from speechbrain.lobes.models.dual_path import Decoder, Encoder
from speechbrain.nnet.losses import get_si_snr_with_pitwrapper
from modules.mamba_masknet import MaskNet


class LRS2Samples(Dataset):
    def __init__(self, root, count):
        self.paths = glob.glob(f"{root}/wav16k/min/tr/mix/*.wav")[:count]
        if not self.paths:
            raise FileNotFoundError(f"No LRS2 train mixtures under {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        mix_path = self.paths[index]
        base = mix_path.rsplit("/mix/", 1)[0]
        name = mix_path.rsplit("/", 1)[-1]
        mix, sr = sf.read(mix_path, dtype="float32")
        s1, sr1 = sf.read(f"{base}/s1/{name}", dtype="float32")
        s2, sr2 = sf.read(f"{base}/s2/{name}", dtype="float32")
        if sr != 16000 or sr1 != sr or sr2 != sr or not (len(mix) == len(s1) == len(s2)):
            raise ValueError(f"Invalid aligned WAV triplet: {name}")
        return torch.from_numpy(mix), torch.from_numpy(__import__("numpy").stack([s1, s2], -1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/content/LRS2-2mix_audio")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Benchmark requires CUDA")
    if torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("This benchmark is configured for Colab Tesla T4 (SM 7.5)")

    dataset = LRS2Samples(args.data_root, args.steps + args.warmup)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)
    encoder = Encoder(kernel_size=16, out_channels=256).cuda()
    decoder = Decoder(in_channels=256, out_channels=1, kernel_size=16,
                      stride=8, bias=False).cuda()
    masknet = MaskNet(enc_dim=256, bot_dim=256, n_spk=2, n_mamba=16,
                      bidirectional=True, d_model=256, d_state=16, expand=2,
                      d_conv=4, fused_add_norm=False, rms_norm=True,
                      residual_in_fp32=False, use_scalar_gate=True).cuda()
    modules = (encoder, decoder, masknet)
    params = [p for module in modules for p in module.parameters()]
    optimizer = torch.optim.Adam(params, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    gpu_samples = []
    stop_sampler = threading.Event()

    def sample_gpu():
        import subprocess
        while not stop_sampler.is_set():
            try:
                value = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True, timeout=2).strip().splitlines()[0]
                gpu_samples.append(float(value))
            except Exception:
                pass
            stop_sampler.wait(1)

    sampler = threading.Thread(target=sample_gpu, daemon=True)
    sampler.start()
    iterator = iter(loader)
    loader_wait = 0.0
    compute_times = []
    torch.cuda.reset_peak_memory_stats()
    try:
        for index in range(args.warmup + args.steps):
            wait_start = time.perf_counter()
            mix, target = next(iterator)
            loader_wait += time.perf_counter() - wait_start
            mix = mix.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.precision == "fp16"):
                encoded = encoder(mix)
                masks = masknet(encoded)
                pred = torch.cat([decoder(encoded * masks[i]).unsqueeze(-1) for i in range(2)], -1)
                if pred.size(1) < mix.size(1):
                    pred = torch.nn.functional.pad(pred, (0, 0, 0, mix.size(1) - pred.size(1)))
                pred = pred[:, :mix.size(1)]
                loss = get_si_snr_with_pitwrapper(target, pred).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at benchmark step {index}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if index >= args.warmup:
                compute_times.append(elapsed)
    finally:
        stop_sampler.set()
        sampler.join(timeout=2)

    avg_step = sum(compute_times) / len(compute_times)
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch={torch.__version__} | scan=CUDA required")
    print(f"steps={len(compute_times)} | mean_step_s={avg_step:.4f} | steps_per_s={1/avg_step:.4f}")
    print(f"loader_wait_total_s={loader_wait:.4f} | loader_wait_per_batch_s={loader_wait/(args.steps+args.warmup):.4f}")
    print(f"peak_vram_gib={torch.cuda.max_memory_allocated()/1024**3:.3f} | sampled_gpu_util_mean={sum(gpu_samples)/len(gpu_samples) if gpu_samples else -1:.1f}%")


if __name__ == "__main__":
    main()
