"""Run offline Longhorn-TasNet speech separation on a WAV file.

Chunking limits GPU memory, but changes context for a bidirectional model.
Use full-file inference for benchmark comparability whenever it fits in VRAM.
"""
import argparse
import os
from pathlib import Path

import torch
import torchaudio

from evaluate_checkpoint import load_hparams, load_modules, separate
from utils.chunked_inference import separate_in_chunks


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hparams", required=True)
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--input", required=True, help="Input WAV file")
    p.add_argument("--output_dir", default="separated_audio")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--chunk_seconds", type=float, default=0.0,
                   help="Optional max GPU chunk duration; 0 means full-file inference")
    p.add_argument("--overlap_seconds", type=float, default=0.5)
    p.add_argument("--downmix", action="store_true",
                   help="Explicitly average multichannel recordings to mono")
    p.add_argument("--resample", action="store_true",
                   help="Explicitly resample input WAV to hparams sample_rate")
    p.add_argument("--scan_backend", choices=("auto", "cuda", "reference"),
                   default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["LONGHORN_SCAN_BACKEND"] = args.scan_backend
    params = load_hparams(args.hparams, {})
    load_modules(params, args.ckpt_path, args.device)

    waveform, rate = torchaudio.load(args.input)
    if waveform.ndim != 2:
        raise ValueError("Input must be a waveform with [channels, samples]")
    if waveform.size(0) != 1:
        if not args.downmix:
            raise ValueError("Multichannel input: use --downmix to convert to mono")
        waveform = waveform.mean(dim=0, keepdim=True)

    target_rate = int(params["sample_rate"])
    if rate != target_rate:
        if not args.resample:
            raise ValueError(
                f"Audio sample rate {rate} differs from model's {target_rate}; "
                "use --resample explicitly"
            )
        waveform = torchaudio.functional.resample(waveform, rate, target_rate)

    audio = waveform.squeeze(0).float().cpu()
    if audio.numel() < int(params["kernel_size"]):
        raise ValueError("Input shorter than the model encoder kernel")
    if not torch.isfinite(audio).all():
        raise ValueError("Input contains NaN or infinity")

    @torch.inference_mode()
    def separate_batch(batch):
        return separate(batch.to(args.device), params).cpu()

    if args.chunk_seconds > 0:
        chunk = max(1, round(args.chunk_seconds * target_rate))
        overlap = max(1, round(args.overlap_seconds * target_rate))
        output = separate_in_chunks(
            audio, separate_batch, chunk_samples=chunk, overlap_samples=overlap,
            num_speakers=int(params["num_spks"]),
        )
    else:
        output = separate_batch(audio.unsqueeze(0))[0]

    output_folder = Path(args.output_dir)
    output_folder.mkdir(parents=True, exist_ok=True)
    for speaker in range(output.shape[1]):
        path = output_folder / f"{Path(args.input).stem}_s{speaker + 1}.wav"
        torchaudio.save(str(path), output[:, speaker].unsqueeze(0),
                        target_rate, encoding="PCM_F", bits_per_sample=32)
        print("Saved:", path)


if __name__ == "__main__":
    main()
