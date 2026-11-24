import csv
import tempfile
import unittest
import wave
from pathlib import Path
from utils.prepare_data_libri import prepare_wsjmix as prepare_librimix


def make_wav(path, sample_rate=8000, frames=160):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(bytes(2 * frames))


class LibriMixPreparationTests(unittest.TestCase):
    def test_generates_aligned_csvs_for_two_speakers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Libri2Mix"
            out = Path(tmp) / "csv"
            for split in ("train-100", "dev", "test"):
                for part in ("mix_clean", "s1", "s2"):
                    folder = root / "wav8k" / "min" / split / part
                    folder.mkdir(parents=True)
                    for item in ("b.wav", "a.wav"):
                        make_wav(folder / item)
            prepare_librimix(str(root), str(out), fs=8000)
            for split in ("train-100", "dev", "test"):
                with (out / f"libri2mix_{split}.csv").open() as fp:
                    records = list(csv.DictReader(fp))
                self.assertEqual(len(records), 2)
                self.assertAlmostEqual(float(records[0]["duration"]), 160 / 8000)
                self.assertTrue(records[0]["mix_wav"].endswith("a.wav"))
                for row in records:
                    for key in ("mix_wav", "s1_wav", "s2_wav"):
                        self.assertTrue(Path(row[key]).is_file())

    def test_train360_and_noise_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train-360", "dev", "test"):
                for part in ("mix_both", "s1", "s2"):
                    folder = root / "wav16k" / "min" / split / part
                    folder.mkdir(parents=True)
                    make_wav(folder / "a.wav", sample_rate=16000)
            prepare_librimix(str(root), str(root / "csv"), fs=16000,
                            train_split="train-360", librimix_addnoise=True)
            with (root / "csv" / "libri2mix_train-360.csv").open() as fp:
                row = next(csv.DictReader(fp))
            self.assertIn("mix_both", row["mix_wav"])

    def test_missing_source_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for part in ("mix_clean", "s1", "s2"):
                (root / "wav8k" / "min" / "train-100" / part).mkdir(parents=True)
            (root / "wav8k" / "min" / "train-100" / "mix_clean" / "a.wav").touch()
            with self.assertRaises(FileNotFoundError):
                prepare_librimix(str(root), str(root / "out"))

    def test_short_source_fails_before_writing_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "wav8k" / "min" / "train-100"
            for part, frames in (("mix_clean", 160), ("s1", 100), ("s2", 160)):
                (split / part).mkdir(parents=True)
                make_wav(split / part / "a.wav", frames=frames)
            out = root / "csv"
            with self.assertRaisesRegex(ValueError, r"frame mismatch in train-100/a\.wav"):
                prepare_librimix(str(root), str(out))
            self.assertFalse((out / "libri2mix_train-100.csv").exists())


if __name__ == "__main__":
    unittest.main()
