#!/usr/bin/env python3
"""Measure SSD DataLoader and one-GPU Size-S LDF FP32 training throughput on A100/CUDA."""
import argparse
import glob
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

os.environ["LONGHORN_SCAN_BACKEND"] = "cuda"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch.utils.data import DataLoader, Dataset
from speechbrain.lobes.models.dual_path import Decoder, Encoder
from speechbrain.nnet.losses import get_si_snr_with_pitwrapper
from modules.mamba_masknet import MaskNet


class LRS2Samples(Dataset):
    def __init__(self, root, count, repeat_seconds=0.0):
        paths = sorted(glob.glob(f"{root}/wav16k/min/tr/mix/*.wav"))
        if not paths:
            raise FileNotFoundError(f"No LRS2 train mixtures under {root}")
        # Spread a small deterministic sample across the full training split.
        indices = np.linspace(0, len(paths) - 1, min(count, len(paths)), dtype=np.int64)
        self.paths = [paths[int(index)] for index in indices]
        self.repeat_samples = int(round(repeat_seconds * 16000)) if repeat_seconds > 0 else 0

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
        targets = np.stack([s1, s2], -1)
        if self.repeat_samples > len(mix):
            reps = (self.repeat_samples + len(mix) - 1) // len(mix)
            mix = np.tile(mix, reps)[: self.repeat_samples]
            targets = np.tile(targets, (reps, 1))[: self.repeat_samples]
        return torch.from_numpy(mix), torch.from_numpy(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/content/LRS2-2mix_audio")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--long-seconds", type=float, default=0.0)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Benchmark requires CUDA")
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    np.random.seed(1306)
    torch.manual_seed(1306)
    torch.cuda.manual_seed_all(1306)

    if args.precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    dataset = LRS2Samples(args.data_root, args.steps + args.warmup, repeat_seconds=args.long_seconds)
    loader_kwargs = {
        "batch_size": 1,
        "shuffle": False,
        "num_workers": args.workers,
        "pin_memory": args.pin_memory,
    }
    if args.workers > 0:
        loader_kwargs["persistent_workers"] = args.persistent_workers
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(dataset, **loader_kwargs)

    encoder = Encoder(kernel_size=16, out_channels=256).cuda()
    decoder = Decoder(in_channels=256, out_channels=1, kernel_size=16, stride=8, bias=False).cuda()
    masknet = MaskNet(
        enc_dim=256, bot_dim=256, n_spk=2, n_mamba=16,
        bidirectional=True, d_model=256, d_state=16, expand=2,
        d_conv=4, fused_add_norm=False, rms_norm=True,
        residual_in_fp32=False, use_scalar_gate=True,
    ).cuda()
    modules = (encoder, decoder, masknet)
    params = [p for module in modules for p in module.parameters()]
    optimizer = torch.optim.Adam(params, lr=1e-4)
    use_fp16 = args.precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    gpu_samples = []
    system_cpu_samples = []
    system_mem_samples_gib = []
    stop_sampler = threading.Event()

    def cpu_counters():
        with open("/proc/stat", encoding="utf-8") as stream:
            values = [int(value) for value in stream.readline().split()[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        return sum(values), idle

    def memory_used_gib():
        values = {}
        with open("/proc/meminfo", encoding="utf-8") as stream:
            for line in stream:
                key, raw = line.split(":", 1)
                values[key] = int(raw.strip().split()[0])
        return (values["MemTotal"] - values["MemAvailable"]) / 1024**2

    def sample_gpu():
        import subprocess
        previous_total, previous_idle = cpu_counters()
        while not stop_sampler.is_set():
            try:
                value = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True, timeout=2,
                ).strip().splitlines()[0]
                gpu_samples.append(float(value))
            except Exception:
                pass
            try:
                total, idle = cpu_counters()
                delta_total = total - previous_total
                delta_idle = idle - previous_idle
                if delta_total > 0:
                    system_cpu_samples.append(100.0 * (1.0 - delta_idle / delta_total))
                previous_total, previous_idle = total, idle
                system_mem_samples_gib.append(memory_used_gib())
            except (OSError, KeyError, ValueError):
                pass
            stop_sampler.wait(0.5)

    sampler = threading.Thread(target=sample_gpu, daemon=True)
    sampler.start()
    iterator = iter(loader)
    loader_wait = 0.0
    compute_times = []
    wall_start = None
    wall_end = None
    grad_norms = []
    losses = []
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)

    try:
        for index in range(args.warmup + args.steps):
            wait_start = time.perf_counter()
            mix, target = next(iterator)
            if index >= args.warmup:
                loader_wait += time.perf_counter() - wait_start
            mix = mix.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            torch.cuda.synchronize()
            if index == args.warmup:
                wall_start = time.perf_counter()
            start = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                encoded = encoder(mix)
                masks = masknet(encoded)
                pred = torch.cat([decoder(encoded * masks[i]).unsqueeze(-1) for i in range(2)], -1)
                if pred.size(1) < mix.size(1):
                    pred = torch.nn.functional.pad(pred, (0, 0, 0, mix.size(1) - pred.size(1)))
                pred = pred[:, :mix.size(1)]
                loss = get_si_snr_with_pitwrapper(target, pred).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at benchmark step {index}")
            scaler.scale(loss / args.grad_accum).backward()
            should_step = ((index + 1) % args.grad_accum) == 0
            if should_step:
                if use_fp16:
                    scaler.unscale_(optimizer)
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 5.0).item())
                if not np.isfinite(gnorm):
                    raise FloatingPointError(f"Non-finite grad norm at step {index}")
                if use_fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if index >= args.warmup:
                    grad_norms.append(gnorm)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if index >= args.warmup:
                compute_times.append(elapsed)
                losses.append(float(loss.item()))
        torch.cuda.synchronize()
        wall_end = time.perf_counter()
    finally:
        stop_sampler.set()
        sampler.join(timeout=2)

    if wall_start is None or wall_end is None:
        raise RuntimeError("Benchmark did not complete its timed steps")
    wall_total = wall_end - wall_start
    avg_step = sum(compute_times) / len(compute_times)
    steps_per_s = len(compute_times) / wall_total
    opt_steps_per_s = steps_per_s / args.grad_accum
    est_epoch_min = (20000.0 / steps_per_s) / 60.0
    summary = {
        "model": "ldf",
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "precision": args.precision,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "workers": args.workers,
        "pin_memory": args.pin_memory,
        "persistent_workers": args.persistent_workers if args.workers > 0 else False,
        "prefetch_factor": args.prefetch_factor if args.workers > 0 else None,
        "grad_accum": args.grad_accum,
        "long_seconds": args.long_seconds,
        "steps": len(compute_times),
        "mean_compute_step_s": round(avg_step, 4),
        "wall_steps_per_s": round(steps_per_s, 4),
        "optimizer_steps_per_s": round(opt_steps_per_s, 4),
        "est_epoch_minutes": round(est_epoch_min, 2),
        "loader_wait_total_s": round(loader_wait, 4),
        "loader_wait_per_batch_s": round(loader_wait / len(compute_times), 4),
        "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        "sampled_gpu_util_mean_pct": round(sum(gpu_samples) / len(gpu_samples), 1) if gpu_samples else None,
        "gpu_util_sample_count": len(gpu_samples),
        "sampled_system_cpu_mean_pct": round(sum(system_cpu_samples) / len(system_cpu_samples), 1) if system_cpu_samples else None,
        "sampled_system_ram_used_mean_gib": round(sum(system_mem_samples_gib) / len(system_mem_samples_gib), 2) if system_mem_samples_gib else None,
        "sampled_system_ram_used_peak_gib": round(max(system_mem_samples_gib), 2) if system_mem_samples_gib else None,
        "mean_loss": round(sum(losses) / len(losses), 4),
        "mean_grad_norm": round(sum(grad_norms) / len(grad_norms), 4) if grad_norms else None,
        "alpha": round(float(masknet.mamba_net.fusion_gate_f.detach().sigmoid().item()), 6),
    }
    print(json.dumps(summary, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
