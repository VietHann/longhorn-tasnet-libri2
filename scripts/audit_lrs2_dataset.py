#!/usr/bin/env python3
"""Verify LRS2-2mix split layout, paired files, WAV health and sample rate."""
import argparse
import os
from pathlib import Path

import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="/content/LRS2-2mix_audio")
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()
    root = Path(args.root)
    base = root / "wav16k" / "min"
    failures = []
    total = 0
    for split in ("tr", "cv", "tt"):
        dirs = {name: base / split / name for name in ("mix", "s1", "s2")}
        if not all(path.is_dir() for path in dirs.values()):
            failures.append(f"{split}: missing one or more mix/s1/s2 directories")
            continue
        names = {key: {p.name for p in path.glob("*.wav")} for key, path in dirs.items()}
        reference = names["mix"]
        for key in ("s1", "s2"):
            missing, extra = reference - names[key], names[key] - reference
            if missing or extra:
                failures.append(f"{split}/{key}: missing={len(missing)}, extra={len(extra)}")
        durations = []
        for name in sorted(reference):
            for key, folder in dirs.items():
                filename = folder / name
                if not filename.is_file():
                    continue
                try:
                    info = sf.info(str(filename))
                    if info.samplerate != args.sample_rate:
                        failures.append(f"{filename}: sample rate {info.samplerate}")
                    durations.append(info.duration) if key == "mix" else None
                except Exception as exc:
                    failures.append(f"{filename}: unreadable ({exc})")
        total += len(reference)
        if durations:
            print(f"{split}: {len(reference)} mixtures; duration min/mean/max="
                  f"{min(durations):.3f}/{sum(durations)/len(durations):.3f}/{max(durations):.3f}s")
    print(f"Total mixtures: {total}")
    if failures:
        print("Dataset audit FAILED:")
        for failure in failures[:100]:
            print(f"- {failure}")
        raise SystemExit(1)
    print("Dataset audit PASS")


if __name__ == "__main__":
    main()
