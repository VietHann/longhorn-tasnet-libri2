#!/usr/bin/env python3
"""Verify LRS2-2mix split layout, paired files, WAV health, alignment and fingerprint."""
import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf


def audit_dataset(root: Path, sample_rate: int = 16000) -> dict:
    base = root / "wav16k" / "min"
    failures = []
    splits_summary = {}
    fingerprint_hasher = hashlib.sha256()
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
        frame_sum = 0
        sorted_names = sorted(reference)
        for name in sorted_names:
            triplet_frames = {}
            for key, folder in dirs.items():
                filename = folder / name
                if not filename.is_file():
                    continue
                try:
                    info = sf.info(str(filename))
                    if info.samplerate != sample_rate:
                        failures.append(f"{filename}: sample rate {info.samplerate}")
                    if info.channels != 1:
                        failures.append(f"{filename}: channels {info.channels}")
                    if info.frames <= 0:
                        failures.append(f"{filename}: empty WAV (frames={info.frames})")
                    triplet_frames[key] = int(info.frames)
                    if key == "mix":
                        durations.append(info.duration)
                        frame_sum += int(info.frames)
                except Exception as exc:
                    failures.append(f"{filename}: unreadable ({exc})")
            if len(triplet_frames) == 3 and len(set(triplet_frames.values())) != 1:
                failures.append(f"{split}/{name}: frame mismatch {triplet_frames}")
            fingerprint_hasher.update(
                f"{split}/{name}:{triplet_frames.get('mix', -1)}:{sample_rate}\n".encode("utf-8")
            )

        total += len(reference)
        if durations:
            summary = {
                "count": len(reference),
                "min_s": round(min(durations), 6),
                "mean_s": round(sum(durations) / len(durations), 6),
                "max_s": round(max(durations), 6),
                "total_frames": frame_sum,
            }
            splits_summary[split] = summary
            print(
                f"{split}: {len(reference)} mixtures; duration min/mean/max="
                f"{min(durations):.3f}/{sum(durations)/len(durations):.3f}/{max(durations):.3f}s"
            )

    print(f"Total mixtures: {total}")
    if failures:
        print("Dataset audit FAILED:")
        for failure in failures[:100]:
            print(f"- {failure}")
        raise SystemExit(1)

    result = {
        "dataset": "LRS2-2mix",
        "root": str(root),
        "sample_rate": sample_rate,
        "total_mixtures": total,
        "total_wavs": total * 3,
        "splits": splits_summary,
        "dataset_fingerprint": fingerprint_hasher.hexdigest(),
    }
    print(f"Dataset fingerprint (SHA-256): {result['dataset_fingerprint']}")
    print("Dataset audit PASS")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="/content/LRS2-2mix_audio")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--fingerprint-out", default=None)
    args = parser.parse_args()
    result = audit_dataset(Path(args.root), sample_rate=args.sample_rate)
    if args.fingerprint_out:
        out_path = Path(args.fingerprint_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
