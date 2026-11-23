"""Preflight checks for separation manifests before expensive GPU training."""

import argparse
import csv
import json
from pathlib import Path

import soundfile as sf


def validate_manifest(csv_path, *, sample_rate, num_speakers=2, max_checks=100):
    if sample_rate not in (8000, 16000):
        raise ValueError("expected a sample rate of 8000 or 16000 Hz")
    if num_speakers not in (2, 3):
        raise ValueError("num_speakers must be 2 or 3")
    if max_checks < 0:
        raise ValueError("max_checks must be zero (all) or positive")
    with open(csv_path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = ["mix_wav", *(f"s{i}_wav" for i in range(1, num_speakers + 1))]
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest missing required columns: {required}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest has no utterances")
    if "ID" in rows[0] and len({r["ID"] for r in rows}) != len(rows):
        raise ValueError("Duplicate utterance IDs in manifest")
    n = len(rows)
    sample_count = n if max_checks == 0 else min(n, max_checks)
    indices = [0] if sample_count == 1 else [round(i * (n - 1) / (sample_count - 1)) for i in range(sample_count)]
    for index in indices:
        row = rows[index]
        lengths = []
        for key in required:
            path = Path(row[key])
            if not path.is_file():
                raise FileNotFoundError(f"Missing WAV in row {index}: {path}")
            info = sf.info(str(path))
            if info.samplerate != sample_rate:
                raise ValueError(f"Sample-rate mismatch in {path}: {info.samplerate} != {sample_rate}")
            if info.channels != 1:
                raise ValueError(f"Expected mono WAV in {path}, found {info.channels} channels")
            if info.frames <= 0:
                raise ValueError(f"Empty WAV in {path}")
            lengths.append(info.frames)
        if len(set(lengths)) != 1:
            raise ValueError(f"Mixture/source frame mismatch at row {index}: {lengths}")
    return {"total_utterances": n, "checked_utterances": sample_count,
            "sample_rate": sample_rate, "num_speakers": num_speakers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--sample_rate", type=int, required=True)
    parser.add_argument("--num_speakers", type=int, default=2)
    parser.add_argument("--max_checks", type=int, default=100, help="0 checks every row")
    args = parser.parse_args()
    result = validate_manifest(args.csv, sample_rate=args.sample_rate,
                               num_speakers=args.num_speakers, max_checks=args.max_checks)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
