import unittest
import torch
from speechbrain.nnet.losses import get_si_snr_with_pitwrapper
from utils.length_aware_loss import pit_loss_with_lengths

class LossTests(unittest.TestCase):
    def test_padding_does_not_affect_loss(self):
        torch.manual_seed(5)
        targets = torch.randn(2, 240, 2)
        estimates = targets + 0.1 * torch.randn_like(targets)
        targets[1, 120:] = 0
        estimates[1, 120:] = torch.randn_like(estimates[1, 120:]) * 5
        lengths = torch.tensor([1., 0.5])
        actual = pit_loss_with_lengths(targets, estimates, lengths, get_si_snr_with_pitwrapper)
        expected = torch.cat([
            get_si_snr_with_pitwrapper(targets[:1], estimates[:1]),
            get_si_snr_with_pitwrapper(targets[1:2, :120], estimates[1:2, :120]),
        ])
        torch.testing.assert_close(actual, expected)
        self.assertNotEqual(actual[1].item(), get_si_snr_with_pitwrapper(targets, estimates)[1].item())

    def test_gradient_flows_and_pit_permutation(self):
        torch.manual_seed(1)
        targets = torch.randn(2, 128, 2)
        estimates = (targets[:, :, [1, 0]] + .1 * torch.randn_like(targets)).detach().requires_grad_(True)
        result = pit_loss_with_lengths(targets, estimates, torch.tensor([1., .75]), get_si_snr_with_pitwrapper)
        result.mean().backward()
        self.assertEqual(tuple(result.shape), (2,))
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.isfinite(estimates.grad).all())
        self.assertEqual(float(estimates.grad[1, 96:].abs().sum()), 0.)

    def test_invalid_lengths(self):
        x = torch.zeros(2, 128, 2)
        with self.assertRaises(ValueError):
            pit_loss_with_lengths(x, x, torch.tensor([1., 0.]), get_si_snr_with_pitwrapper)
        with self.assertRaises(ValueError):
            pit_loss_with_lengths(x, x, torch.tensor([1.]), get_si_snr_with_pitwrapper)

if __name__ == '__main__':
    unittest.main()
