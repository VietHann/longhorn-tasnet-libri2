"""Measure Longhorn-TasNet inference latency, throughput and peak GPU memory.

Run with a compiled CUDA scan for meaningful GPU numbers. Uses synthetic
speech-shaped tensors to isolate model compute; SI-SNRi is not measured here.
"""

import argparse
import json
import os
import statistics
import time

import torch

from evaluate_checkpoint import load_hparams, load_modules, separate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hparams", required=True)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--scan_backend", choices=("cuda", "reference", "auto"), default="cuda")
    parser.add_argument("--seconds", type=float, nargs="+", default=[3., 10.])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.warmup < 0 or args.repeats <= 0 or any(s <= 0 for s in args.seconds):
        raise ValueError("batch_size, seconds and repeats must be positive; warmup nonnegative")
    os.environ["LONGHORN_SCAN_BACKEND"] = args.scan_backend
    hparams = load_hparams(args.hparams, {})
    load_modules(hparams, args.ckpt_path, args.device)
    is_cuda = str(args.device).startswith("cuda")
    results = []

    def synchronize():
        if is_cuda:
            torch.cuda.synchronize(args.device)

    with torch.inference_mode():
        for seconds in args.seconds:
            samples = max(1, round(seconds * int(hparams["sample_rate"])))
            data = torch.randn((args.batch_size, samples), device=args.device)
            try:
                for _ in range(args.warmup):
                    _ = separate(data, hparams)
                synchronize()
                if is_cuda:
                    torch.cuda.reset_peak_memory_stats(args.device)
                timings = []
                for _ in range(args.repeats):
                    synchronize()
                    start = time.perf_counter()
                    result = separate(data, hparams)
                    synchronize()
                    timings.append(time.perf_counter() - start)
                    if result.shape != (args.batch_size, samples, int(hparams["num_spks"])):
                        raise RuntimeError(f"Invalid output shape: {result.shape}")
                median = statistics.median(timings)
                results.append({
                    "duration_s": seconds,
                    "batch_size": args.batch_size,
                    "median_latency_s": round(median, 4),
                    "rtf_per_audio_stream": round(median / seconds, 4),
                    "aggregate_rtf": round(median / (seconds * args.batch_size), 4),
                    "peak_gpu_mib": round(torch.cuda.max_memory_allocated(args.device) / 2**20, 1) if is_cuda else None,
                    "status": "ok",
                })
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                results.append({"duration_s": seconds, "batch_size": args.batch_size, "status": "oom"})
                if is_cuda:
                    torch.cuda.empty_cache()

    print(json.dumps({
        "device": str(args.device),
        "scan_backend_requested": args.scan_backend,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
