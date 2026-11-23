"""Check Kaggle-compatible LibriMix data path handling without a TPU."""

from pathlib import Path
import tempfile
import unittest

from tpu.data_paths import validate_librimix_root


class DataPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "Libri2Mix"

    def _prepare(self):
        for split in ("train-100", "dev", "test"):
            for name in ("mix_clean", "s1", "s2"):
                path = self.root / "wav8k" / "min" / split / name
                path.mkdir(parents=True, exist_ok=True)
                (path / "sample.wav").touch()

    def test_exact_dataset_root(self):
        self._prepare()
        actual = validate_librimix_root(
            self.root, sample_rate=8000, num_speakers=2,
            train_split="train-100",
        )
        self.assertEqual(actual, self.root.resolve())

    def test_rejects_suffix_instead_of_dataset_root(self):
        self._prepare()
        with self.assertRaisesRegex(FileNotFoundError, "dataset root"):
            validate_librimix_root(
                self.root / "wav8k" / "min",
                sample_rate=8000, num_speakers=2, train_split="train-100",
            )

    def test_rejects_missing_source(self):
        self._prepare()
        (self.root / "wav8k/min/dev/s2/sample.wav").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "No WAV"):
            validate_librimix_root(
                self.root, sample_rate=8000, num_speakers=2,
                train_split="train-100",
            )

    def test_rejects_missing_root(self):
        with self.assertRaisesRegex(FileNotFoundError, "LibriMix root"):
            validate_librimix_root(
                self.root, sample_rate=8000, num_speakers=2,
                train_split="train-100",
            )


if __name__ == "__main__":
    unittest.main()
