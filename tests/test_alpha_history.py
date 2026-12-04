import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from utils.alpha_history import (
    record_checkpoint_alpha,
    record_initial_alpha,
    save_alpha_history,
)


class AlphaHistoryTests(unittest.TestCase):
    def test_shared_gate_and_resume(self):
        model = nn.Module()
        model.fusion_gate_f = nn.Parameter(torch.zeros(()))
        model.block = nn.Module()
        model.block.fusion_gate_f = model.fusion_gate_f
        wrapped = nn.Sequential(model)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alpha_history.txt"
            csv_path = Path(directory) / "alpha_history.csv"
            record_initial_alpha(wrapped, directory)
            self.assertIn("0,0,0.50000000,0.50000000", csv_path.read_text(encoding="utf-8"))
            save_alpha_history(wrapped, directory, 0, global_step=100)
            with torch.no_grad():
                model.fusion_gate_f.fill_(torch.logit(torch.tensor(0.75)))
            record_checkpoint_alpha(wrapped, directory, 1, 150)
            save_alpha_history(wrapped, directory, 1, global_step=200)
            save_alpha_history(wrapped, directory, 2, global_step=300)
            alpha = model.fusion_gate_f.detach().sigmoid().item()
            self.assertAlmostEqual(alpha, 0.75, places=6)
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                f"0, 0.50000000\n1, {alpha:.8f}\n2, {alpha:.8f}\n",
            )
            with torch.no_grad():
                model.fusion_gate_f.zero_()
            save_alpha_history(wrapped, directory, 1, global_step=200)
            self.assertEqual(path.read_text(encoding="utf-8"), "0, 0.50000000\n1, 0.50000000\n")
            save_alpha_history(wrapped, directory, 0, global_step=100)
            self.assertEqual(path.read_text(encoding="utf-8"), "0, 0.50000000\n")
            self.assertTrue((Path(directory) / "alpha_history.png").is_file())

    def test_baseline_does_not_create_history(self):
        with tempfile.TemporaryDirectory() as directory:
            save_alpha_history(nn.Linear(2, 2), directory, 0)
            self.assertFalse((Path(directory) / "alpha_history.txt").exists())


if __name__ == "__main__":
    unittest.main()
