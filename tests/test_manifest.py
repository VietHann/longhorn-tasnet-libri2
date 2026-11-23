import csv
import tempfile
import unittest
import wave
from pathlib import Path

from utils.validate_manifest import validate_manifest


def make_wav(path, rate=8000, frames=300):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(bytes(frames * 2))


class ManifestTests(unittest.TestCase):
    def test_valid_manifest_and_sample_rate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("mix", "s1", "s2"):
                make_wav(root / (name + ".wav"))
            manifest = root / "meta.csv"
            with manifest.open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["ID", "mix_wav", "s1_wav", "s2_wav"]
                )
                writer.writeheader()
                writer.writerow({
                    "ID": "1",
                    "mix_wav": str(root / "mix.wav"),
                    "s1_wav": str(root / "s1.wav"),
                    "s2_wav": str(root / "s2.wav"),
                })
            result = validate_manifest(manifest, sample_rate=8000)
            self.assertEqual(result["checked_utterances"], 1)
            with self.assertRaisesRegex(ValueError, "Sample-rate mismatch"):
                validate_manifest(manifest, sample_rate=16000)
            make_wav(root / "s2.wav", frames=200)
            with self.assertRaisesRegex(ValueError, "frame mismatch"):
                validate_manifest(manifest, sample_rate=8000)


if __name__ == "__main__":
    unittest.main()
