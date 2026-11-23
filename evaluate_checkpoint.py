"""Load a trained checkpoint, evaluate it on a test set, and write per-utterance
SDR / SDRi / SI-SNR / SI-SNRi plus an averaged row to a CSV file — mirroring
the `save_results` routine used during training.

Example:
    CUDA_VISIBLE_DEVICES=2 python evaluate_checkpoint.py \
        --hparams hparams/WSJ0Mix/lrs2.yaml \
        --ckpt_path /project/anhlt/lab-ss/LongHorn-TasNet-Libri/results/LibriMix/LRS2-M-16k/2406/save/CKPT+2026-05-27+09-02-13+00 \
        --test_data /project/anhlt/lab-ss/LongHorn-TasNet-Libri/results/LibriMix/LRS2-M-16k/2406/save/lrs2_tt.csv\
        --output_csv test_results_LRS2-M.csv
"""

import argparse
import csv
import itertools
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hparams", required=True, help="Path to the model hparams YAML file.")
    p.add_argument("--ckpt_path", required=True, help="Directory containing *.ckpt weight files (encoder.ckpt, decoder.ckpt, masknet.ckpt).")
    p.add_argument("--test_data", default=None, help="CSV listing test utterances. Overrides hparams['test_data'].")
    p.add_argument("--data_folder", default=None, help="Optional override for hparams['data_folder'].")
    p.add_argument("--output_csv", default="test_results.csv", help="Output CSV path.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_hparams(hparams_file, overrides_dict):
    overrides = ""
    for k, v in overrides_dict.items():
        if v is not None:
            overrides += f"{k}: {v}\n"
    with open(hparams_file) as f:
        hparams = load_hyperpyyaml(f, overrides)
    return hparams


def load_modules(hparams, ckpt_path, device):
    for name, mod in hparams["modules"].items():
        weight_file = os.path.join(ckpt_path, name + ".ckpt")
        mod.load_state_dict(torch.load(weight_file, map_location="cpu", weights_only=True))
        mod.to(device)
        mod.eval()


def dataio_prep(hparams):
    test_data = sb.dataio.dataset.DynamicItemDataset.from_csv(
        csv_path=hparams["test_data"],
        replacements={"data_root": hparams["data_folder"]},
    )
    datasets = [test_data]

    @sb.utils.data_pipeline.takes("mix_wav")
    @sb.utils.data_pipeline.provides("mix_sig")
    def audio_pipeline_mix(mix_wav):
        return sb.dataio.dataio.read_audio(mix_wav)

    @sb.utils.data_pipeline.takes("s1_wav")
    @sb.utils.data_pipeline.provides("s1_sig")
    def audio_pipeline_s1(s1_wav):
        return sb.dataio.dataio.read_audio(s1_wav)

    @sb.utils.data_pipeline.takes("s2_wav")
    @sb.utils.data_pipeline.provides("s2_sig")
    def audio_pipeline_s2(s2_wav):
        return sb.dataio.dataio.read_audio(s2_wav)

    sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline_mix)
    sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline_s1)
    sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline_s2)

    out_keys = ["id", "mix_sig", "s1_sig", "s2_sig"]
    if hparams["num_spks"] == 3:
        @sb.utils.data_pipeline.takes("s3_wav")
        @sb.utils.data_pipeline.provides("s3_sig")
        def audio_pipeline_s3(s3_wav):
            return sb.dataio.dataio.read_audio(s3_wav)

        sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline_s3)
        out_keys.append("s3_sig")

    sb.dataio.dataset.set_output_keys(datasets, out_keys)
    return test_data


@torch.no_grad()
def separate(mix, hparams):
    mix_w = hparams["Encoder"](mix)
    est_mask = hparams["MaskNet"](mix_w)
    sep_h = mix_w.unsqueeze(0) * est_mask

    est_source = torch.cat(
        [hparams["Decoder"](sep_h[i]).unsqueeze(-1) for i in range(hparams["num_spks"])],
        dim=-1,
    )

    T_origin = mix.size(1)
    T_est = est_source.size(1)
    if T_origin > T_est:
        est_source = F.pad(est_source, (0, 0, 0, T_origin - T_est))
    else:
        est_source = est_source[:, :T_origin, :]
    return est_source


def evaluate(args):
    overrides = {}
    if args.test_data is not None:
        overrides["test_data"] = args.test_data
    if args.data_folder is not None:
        overrides["data_folder"] = args.data_folder

    hparams = load_hparams(args.hparams, overrides)
    load_modules(hparams, args.ckpt_path, args.device)

    # PIT SI-SNR wrapper — returns NEGATIVE SI-SNR (loss), matching training.
    loss_fn = hparams["loss"]

    def _si_sdr_per_source(est_source, target_source, eps=1e-8):
        """Compute SI-SDR (dB) per source for tensors shaped (B, T, C)."""
        est_zm = est_source - est_source.mean(dim=1, keepdim=True)
        tgt_zm = target_source - target_source.mean(dim=1, keepdim=True)

        dot = torch.sum(est_zm * tgt_zm, dim=1, keepdim=True)
        tgt_energy = torch.sum(tgt_zm**2, dim=1, keepdim=True).clamp_min(eps)
        proj = (dot / tgt_energy) * tgt_zm
        noise = est_zm - proj

        ratio = torch.sum(proj**2, dim=1) / torch.sum(noise**2, dim=1).clamp_min(eps)
        return 10.0 * torch.log10(ratio.clamp_min(eps))

    def pit_si_sdr_db(targets, estimates):
        """Compute PIT SI-SDR (dB) for tensors shaped (B, T, C)."""
        num_spks = targets.size(-1)
        perm_scores = []
        for p in itertools.permutations(range(num_spks)):
            perm_est = estimates[:, :, list(p)]
            score = _si_sdr_per_source(perm_est, targets).mean(dim=-1)  # (B,)
            perm_scores.append(score)
        best_scores, _ = torch.stack(perm_scores, dim=-1).max(dim=-1)
        return best_scores.mean()

    test_data = dataio_prep(hparams)
    test_loader = sb.dataio.dataloader.make_dataloader(
        test_data, batch_size=1, num_workers=4, pin_memory=True,
    )

    csv_columns = ["snt_id", "si-snr", "si-snr_i", "si-sdr", "si-sdr_i"]
    all_sisnrs, all_sisnrs_i = [], []
    all_sisdres, all_sisdres_i = [], []

    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)) or ".", exist_ok=True)
    with open(args.output_csv, "w") as f:
        writer = csv.DictWriter(f, fieldnames=csv_columns)
        writer.writeheader()

        for batch in tqdm(test_loader, dynamic_ncols=True):
            mix, _ = batch.mix_sig
            snt_id = batch.id
            tgt_list = [batch.s1_sig, batch.s2_sig]
            if hparams["num_spks"] == 3:
                tgt_list.append(batch.s3_sig)

            mix = mix.to(args.device)
            targets = torch.cat(
                [tgt_list[i][0].unsqueeze(-1) for i in range(hparams["num_spks"])],
                dim=-1,
            ).to(args.device)

            predictions = separate(mix, hparams)

            # SI-SNR via PIT wrapper (negative = loss)
            sisnr = loss_fn(targets, predictions)
            mixture_signal = torch.stack([mix] * hparams["num_spks"], dim=-1).to(targets.device)
            sisnr_baseline = loss_fn(targets, mixture_signal)
            sisnr_i = sisnr - sisnr_baseline

            sisnr_value = -sisnr.mean().item() if sisnr.numel() > 1 else -sisnr.item()
            sisnr_i_value = -sisnr_i.mean().item() if sisnr_i.numel() > 1 else -sisnr_i.item()
            sisdr_value = pit_si_sdr_db(targets, predictions).item()
            sisdr_baseline = pit_si_sdr_db(targets, mixture_signal).item()
            sisdr_i_value = sisdr_value - sisdr_baseline

            writer.writerow({
                "snt_id": snt_id[0],
                "si-snr": sisnr_value,
                "si-snr_i": sisnr_i_value,
                "si-sdr": sisdr_value,
                "si-sdr_i": sisdr_i_value,
            })

            all_sisnrs.append(sisnr_value)
            all_sisnrs_i.append(sisnr_i_value)
            all_sisdres.append(sisdr_value)
            all_sisdres_i.append(sisdr_i_value)

        writer.writerow({
            "snt_id": "avg",
            "si-snr": np.array(all_sisnrs).mean(),
            "si-snr_i": np.array(all_sisnrs_i).mean(),
            "si-sdr": np.array(all_sisdres).mean(),
            "si-sdr_i": np.array(all_sisdres_i).mean(),
        })

    print(f"Mean SI-SNR : {np.array(all_sisnrs).mean():.4f}")
    print(f"Mean SI-SNRi: {np.array(all_sisnrs_i).mean():.4f}")
    print(f"Mean SI-SDR : {np.array(all_sisdres).mean():.4f}")
    print(f"Mean SI-SDRi: {np.array(all_sisdres_i).mean():.4f}")
    print(f"Saved to: {args.output_csv}")


if __name__ == "__main__":
    evaluate(parse_args())
