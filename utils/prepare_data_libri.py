"""Prepare validated, deterministic Libri2Mix/Libri3Mix CSV manifests.

The dataset layout is:
  <data_folder>/wav8k|min|train-100|mix_clean/<utterance>.wav
The sampling-rate directory can also be wav16k; min is the chosen mode.
"""
import csv
import os
from pathlib import Path
import soundfile as sf


def prepare_wsjmix(datapath, savepath, n_spks=2, skip_prep=False,
                   librimix_addnoise=False, fs=8000, train_split="train-100"):
    """Backward-compatible entry point used by the training recipe."""
    if skip_prep:
        return
    if fs not in (8000, 16000):
        raise ValueError(f"LibriMix sample rate must be 8000 or 16000, got {fs}")
    if n_spks not in (2, 3):
        raise ValueError(f"Only Libri2Mix/Libri3Mix are supported, got {n_spks}")
    if train_split not in ("train-100", "train-360"):
        raise ValueError(f"Unsupported LibriMix train split: {train_split!r}")

    os.makedirs(savepath, exist_ok=True)
    prefix = f"libri{n_spks}mix"
    mix_name = "mix_both" if librimix_addnoise else "mix_clean"
    root = Path(datapath) / f"wav{fs // 1000}k" / "min"
    for split in (train_split, "dev", "test"):
        split_root = root / split
        mix_dir = split_root / mix_name
        files = sorted(p.name for p in mix_dir.glob("*.wav"))
        if not files:
            raise FileNotFoundError(f"No WAV mixtures found in {mix_dir}")
        source_dirs = [split_root / f"s{i}" for i in range(1, n_spks + 1)]
        for source_dir in source_dirs:
            missing = [name for name in files if not (source_dir / name).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} references in {source_dir}; first: {missing[0]}"
                )
        manifest = Path(savepath) / f"{prefix}_{split}.csv"
        columns = ["ID", "duration", "mix_wav", "mix_wav_format", "mix_wav_opts"]
        for i in range(1, n_spks + 1):
            columns.extend([f"s{i}_wav", f"s{i}_wav_format", f"s{i}_wav_opts"])
        rows = []
        for idx, filename in enumerate(files):
            mixture = mix_dir / filename
            sources = [source_dir / filename for source_dir in source_dirs]
            lengths = {}
            for path in (mixture, *sources):
                metadata = sf.info(str(path))
                if metadata.samplerate != fs or metadata.channels != 1:
                    raise ValueError(
                        f"Invalid sample rate or channels in {path}: "
                        f"{metadata.samplerate} Hz, {metadata.channels} channels"
                    )
                if metadata.frames <= 0:
                    raise ValueError(f"Empty WAV: {path}")
                lengths[path.parent.name] = metadata.frames
            if len(set(lengths.values())) != 1:
                raise ValueError(f"Mixture/source frame mismatch in {split}/{filename}: {lengths}")
            row = {"ID": idx, "duration": lengths[mix_name] / fs,
                   "mix_wav": str(mixture), "mix_wav_format": "wav", "mix_wav_opts": None}
            for i, source in enumerate(sources, 1):
                row[f"s{i}_wav"] = str(source)
                row[f"s{i}_wav_format"] = "wav"
                row[f"s{i}_wav_opts"] = None
            rows.append(row)
        with manifest.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
