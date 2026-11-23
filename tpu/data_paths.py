"""Validate LibriMix source WAV layout before TPU training.

The data root follows the Kaggle branch: /kaggle/working/Libri2Mix.
This module is deliberately independent of TorchTPU and SpeechBrain.
"""

from pathlib import Path


def validate_librimix_root(
    folder, *, sample_rate, num_speakers, train_split, add_noise=False
):
    """Return an absolute LibriMix root, failing early on missing WAV folders.

    `folder` must point to Libri2Mix, NOT its wav8k/min subdirectory.
    File metadata and audio length checks remain in the existing preparer.
    """
    root = Path(folder).expanduser().resolve()
    if sample_rate not in (8000, 16000):
        raise ValueError(f"Unsupported LibriMix sample rate: {sample_rate}")
    if num_speakers not in (2, 3):
        raise ValueError(f"Unsupported speaker count: {num_speakers}")
    if train_split not in ("train-100", "train-360"):
        raise ValueError(f"Unsupported training split: {train_split}")
    if not root.is_dir():
        raise FileNotFoundError(
            f"LibriMix root not found: {root}. "
            "On Kaggle, extract/mount the dataset at /kaggle/working/Libri2Mix "
            "or override --data-folder."
        )

    wave_root = root / f"wav{sample_rate // 1000}k" / "min"
    mix_folder = "mix_both" if add_noise else "mix_clean"
    for split in (train_split, "dev", "test"):
        for subfolder in (mix_folder,) + tuple(
            f"s{i}" for i in range(1, num_speakers + 1)
        ):
            directory = wave_root / split / subfolder
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Missing LibriMix directory: {directory}. "
                    f"Pass the dataset root (e.g. {root}), not wav8k/min."
                )
            if not next(directory.glob("*.wav"), None):
                raise FileNotFoundError(
                    f"No WAV audio found in required directory: {directory}"
                )
    return root
