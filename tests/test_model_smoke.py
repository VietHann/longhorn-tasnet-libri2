"""End-to-end CPU smoke test of the TasNet + bidirectional Longhorn path."""
import unittest

import torch
import torch.nn.functional as F
from speechbrain.lobes.models.dual_path import Encoder, Decoder
from speechbrain.nnet.losses import get_si_snr_with_pitwrapper

from modules.mamba_masknet import MaskNet


class ModelSmokeTests(unittest.TestCase):
    def test_small_model_forward_backward(self):
        torch.manual_seed(12)
        encoder = Encoder(kernel_size=16, out_channels=8)
        decoder = Decoder(in_channels=8, out_channels=1,
                          kernel_size=16, stride=8, bias=False)
        masknet = MaskNet(
            enc_dim=8, bot_dim=8, n_spk=2, d_model=8,
            n_mamba=1, bidirectional=True, d_state=4, expand=1, d_conv=2,
            fused_add_norm=False, rms_norm=True,
        )
        audio = torch.randn(1, 256)
        features = encoder(audio)
        masks = masknet(features)
        self.assertEqual(tuple(masks.shape), (2, 1, 8, features.shape[-1]))
        estimated = torch.cat(
            [decoder(features * masks[i]).unsqueeze(-1) for i in range(2)],
            dim=-1,
        )
        if estimated.size(1) < audio.size(1):
            estimated = F.pad(estimated, (0, 0, 0, audio.size(1) - estimated.size(1)))
        estimated = estimated[:, :audio.size(1), :]
        self.assertEqual(tuple(estimated.shape), (1, 256, 2))
        targets = torch.randn_like(estimated)
        loss = get_si_snr_with_pitwrapper(targets, estimated).mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(
            any(p.grad is not None and torch.isfinite(p.grad).all()
                for p in masknet.parameters())
        )


if __name__ == "__main__":
    unittest.main()
