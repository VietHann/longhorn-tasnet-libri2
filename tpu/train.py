"""Independent TorchTPU training entry point using the original model and loss.

Unlike the CUDA training recipe, this runner uses torch.distributed's native
tpu_dist backend. The original architecture, gate, YAML and CUDA path are not
edited. CPU mode is available for a tiny integration dry-run.
"""

import argparse
import contextlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml

from modules.mamba_blocks import MambaBlocksSequential
from tpu.scan import install_scan_backend
from train_wsj0mix import dataio_prep
from utils.audio_crop import crop_aligned
from utils.alpha_history import save_alpha_history
from utils.length_aware_loss import pit_loss_with_lengths
from utils.lr_schedule import make_warmup_cosine_scheduler
from utils.prepare_data_libri import prepare_wsjmix


class Separator(nn.Module):
    """Exact encoder -> masknet -> decoder graph from Separation.compute_forward."""

    def __init__(self, hparams):
        super().__init__()
        self.encoder = hparams["Encoder"]
        self.masknet = hparams["MaskNet"]
        self.decoder = hparams["Decoder"]
        self.num_speakers = int(hparams["num_spks"])

    def forward(self, mix):
        mix_w = self.encoder(mix)
        masks = self.masknet(mix_w)
        separated = mix_w.unsqueeze(0) * masks
        sources = torch.cat(
            [self.decoder(separated[i]).unsqueeze(-1)
             for i in range(self.num_speakers)], dim=-1
        )
        length = mix.size(1)
        if sources.size(1) < length:
            sources = F.pad(sources, (0, 0, 0, length - sources.size(1)))
        else:
            sources = sources[:, :length, :]
        return sources


def reset_as_original(model):
    # Matches train_wsj0mix.py: reset submodules, then restore specialized
    # Longhorn dt projection init and stacked block initialization.
    for module in model.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    for module in model.modules():
        if isinstance(module, MambaBlocksSequential):
            module.reinitialize()


def augment_cpu(mix, targets, lengths, hp):
    """Original train_augment transformations, performed on CPU for audio IO."""
    if hp["use_speedperturb"] or hp["use_rand_shift"]:
        noise = mix - targets.sum(-1)
        new_targets = []
        for i in range(targets.shape[-1]):
            source = targets[:, :, i]
            if hp["use_speedperturb"]:
                source = hp["speed_perturb"](source)
            if hp["use_rand_shift"]:
                shift = int(torch.randint(hp["min_shift"], hp["max_shift"], (1,)))
                source = torch.roll(source, shifts=shift, dims=1)
            new_targets.append(source)
        target_length = min(t.size(1) for t in new_targets)
        targets = torch.stack(
            [s[:, :target_length] for s in new_targets], dim=-1
        )
        if hp["use_speedperturb"]:
            noise = hp["speed_perturb"](noise)
            length = min(targets.size(1), noise.size(1))
            targets = targets[:, :length, :]
            mix = targets.sum(-1) + noise[:, :length]
        else:
            mix = targets.sum(-1) + noise[:, :target_length]

    if hp["use_wavedrop"]:
        mix = hp["drop_chunk"](mix, lengths)
        mix = hp["drop_freq"](mix)

    if hp["limit_training_signal_len"]:
        mix, targets, lengths = crop_aligned(
            mix, targets, lengths, int(hp["training_signal_len"])
        )
    return mix, targets, lengths


def make_batch(batch, hp, device, training):
    mix, lengths = batch.mix_sig
    signals = [batch.s1_sig, batch.s2_sig]
    if hp["num_spks"] == 3:
        signals.append(batch.s3_sig)
    targets = torch.cat(
        [sample[0].unsqueeze(-1) for sample in signals], dim=-1
    )
    if training:
        mix, targets, lengths = augment_cpu(mix, targets, lengths, hp)
    return (
        mix.to(device),
        targets.to(device),
        lengths.to(device),
    )


def make_loader(dataset, *, batch_size, workers, rank, world, training):
    sampler = None
    if world > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(
            dataset, num_replicas=world, rank=rank,
            shuffle=training, drop_last=training
        )
    loader = sb.dataio.dataloader.make_dataloader(
        dataset,
        batch_size=batch_size if training else 1,
        num_workers=workers,
        shuffle=training and sampler is None,
        sampler=sampler,
        drop_last=training,
        pin_memory=False,
    )
    return loader, sampler


def synchronize_average(total, count, device):
    stats = torch.tensor([total, count], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return (stats[0] / stats[1].clamp_min(1)).item()


def save_checkpoint(path, model, optimizer, scheduler, epoch, best):
    module = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    temp = path.with_suffix(".tmp")
    torch.save({
        "model": module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best_valid_loss": best,
    }, temp)
    os.replace(temp, path)


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hparams", default="hparams/WSJ0Mix/mambatasnet_M-V3.yaml")
    p.add_argument("--data-folder", default=None,
                   help="Libri2Mix root, default from YAML (/kaggle/working/Libri2Mix); do not append wav8k/min")
    p.add_argument("--output-dir", default="results/LibriMix/TPU-v5e")
    p.add_argument("--device", default="tpu", choices=("tpu", "cpu"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--precision", choices=("bf16", "fp32"), default=None)
    p.add_argument("--scan-chunk-size", type=int, default=64)
    p.add_argument("--compile-scan", action="store_true",
                   help="Experimental torch.compile backend=tpu for prefix operator")
    p.add_argument("--skip-prep", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true",
                   help="Only one training and validation batch, one epoch")
    p.add_argument("--max-train-batches", type=int, default=0)
    p.add_argument("--max-valid-batches", type=int, default=0)
    return p.parse_args()


def main():
    args = args_parser()
    if args.scan_chunk_size < 1 or args.num_workers < 0:
        raise ValueError("scan chunk size must be positive and workers nonnegative")
    if args.compile_scan and args.device != "tpu":
        raise ValueError("--compile-scan requires --device tpu")
    # Imported torch_tpu registers the native device if the wheel is installed.
    if args.device == "tpu":
        try:
            import torch_tpu  # noqa: F401
            device = torch.device("tpu")
            sample = torch.ones(1, device=device)
            _ = sample.cpu()
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "TorchTPU device unavailable. Install torch_tpu on a real TPU VM."
            ) from exc
    else:
        device = torch.device("cpu")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        dist.init_process_group(backend="tpu_dist" if args.device == "tpu" else "gloo")
    try:
        install_scan_backend(
            chunk_size=args.scan_chunk_size, compile_chunks=args.compile_scan
        )
        with open(args.hparams, encoding="utf-8") as stream:
            hp = load_hyperpyyaml(stream)
        if hp.get("dataset_type", "librimix") != "librimix":
            raise ValueError("This isolated TPU runner supports LibriMix only")
        if hp.get("dynamic_mixing"):
            raise ValueError("dynamic_mixing is not supported in TPU runner")
        if hp.get("pretrained_separator"):
            raise ValueError("pretrained_separator is not supported; use --resume")
        if hp["num_spks"] not in (2, 3):
            raise ValueError("Expected 2 or 3 speakers")

        train_split = Path(hp["train_data"]).stem.split("_")[-1]
        from tpu.data_paths import validate_librimix_root

        hp["data_folder"] = str(validate_librimix_root(
            args.data_folder or hp["data_folder"],
            sample_rate=int(hp["sample_rate"]),
            num_speakers=int(hp["num_spks"]),
            train_split=train_split,
            add_noise=bool(hp.get("librimix_addnoise", False)),
        ))
        save_dir = Path(args.output_dir).resolve()
        manifests = save_dir / "manifests"
        hp["train_data"] = str(manifests / f"libri{hp['num_spks']}mix_{train_split}.csv")
        hp["valid_data"] = str(manifests / f"libri{hp['num_spks']}mix_dev.csv")
        hp["test_data"] = str(manifests / f"libri{hp['num_spks']}mix_test.csv")
        epochs = int(args.epochs or hp["N_epochs"])
        batch_size = int(args.batch_size or hp["batch_size"])
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch-size must be positive")
        precision = args.precision or ("bf16" if hp["precision"] is True else
                                       "fp32" if hp["precision"] is False else hp["precision"])
        if precision not in ("fp32", "bf16"):
            raise ValueError("TPU runner supports bf16 or fp32 only")
        max_train = 1 if args.smoke_test else args.max_train_batches
        max_valid = 1 if args.smoke_test else args.max_valid_batches
        if args.smoke_test:
            epochs = 1

        if rank == 0:
            save_dir.mkdir(parents=True, exist_ok=True)
            manifests.mkdir(parents=True, exist_ok=True)
            if not args.skip_prep:
                prepare_wsjmix(
                    hp["data_folder"], str(manifests), n_spks=hp["num_spks"],
                    fs=hp["sample_rate"], train_split=train_split,
                    librimix_addnoise=hp.get("librimix_addnoise", False)
                )
        if world > 1:
            dist.barrier()
        for key in ("train_data", "valid_data", "test_data"):
            if not Path(hp[key]).exists():
                raise FileNotFoundError(f"Missing {key}: {hp[key]}")

        train_data, valid_data, _ = dataio_prep(hp)
        train_loader, train_sampler = make_loader(
            train_data, batch_size=batch_size, workers=args.num_workers,
            rank=rank, world=world, training=True
        )
        valid_loader, _ = make_loader(
            valid_data, batch_size=1, workers=args.num_workers,
            rank=rank, world=world, training=False
        )
        # Constructed before per-rank RNG seeding: identical weights per rank.
        model = Separator(hp)
        reset_as_original(model)
        model = model.to(device)
        torch.manual_seed(int(hp["seed"]) + rank)
        random.seed(int(hp["seed"]) + rank)
        np.random.seed((int(hp["seed"]) + rank) % (2 ** 32))
        if world > 1:
            model = nn.parallel.DistributedDataParallel(model, device_ids=None)
        optimizer = hp["optimizer"](model.parameters())
        optimizer.zero_grad(set_to_none=True)
        steps_per_epoch = min(len(train_loader), max_train) if max_train else len(train_loader)
        if steps_per_epoch < 1:
            raise ValueError("No training batches: inspect dataset and batch size")
        scheduler = make_warmup_cosine_scheduler(
            optimizer,
            warmup_steps=int(hp.get("n_warmup_step", 0)),
            total_steps=max(1, steps_per_epoch * epochs),
            min_factor=float(hp.get("percent_lr", 0.01)),
        )
        best = math.inf
        start_epoch = 1
        last_path = save_dir / "last.pt"
        if args.resume:
            checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
            unwrapped = model.module if world > 1 else model
            unwrapped.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(device)
            scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = checkpoint["epoch"] + 1
            best = checkpoint["best_valid_loss"]

        if rank == 0:
            print(json.dumps({
                "device": str(device), "world_size": world, "epochs": epochs,
                "batch_size_per_device": batch_size, "precision": precision,
                "scan_chunk_size": args.scan_chunk_size,
                "model_parameters": sum(p.numel() for p in model.parameters()),
                "dataset": str(hp["train_data"]),
                "note": "Architecture and original Longhorn math unchanged",
            }, ensure_ascii=False), flush=True)
        amp = (torch.autocast(device_type=args.device, dtype=torch.bfloat16)
               if precision == "bf16" else contextlib.nullcontext())

        for epoch in range(start_epoch, epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            model.train()
            train_sum = 0.0
            train_count = 0
            started = time.monotonic()
            for index, batch in enumerate(train_loader):
                if max_train and index >= max_train:
                    break
                mix, targets, lengths = make_batch(batch, hp, device, True)
                optimizer.zero_grad(set_to_none=True)
                with amp:
                    estimates = model(mix)
                    losses = pit_loss_with_lengths(targets, estimates, lengths, hp["loss"])
                    if not torch.isfinite(losses).all().item():
                        raise FloatingPointError("Non-finite PIT loss; stopping safely")
                    if hp["threshold_byloss"]:
                        # Keep fixed shapes on TPU instead of dynamic boolean
                        # indexing, which can force graph recompilation.
                        valid = losses > hp["threshold"]
                        if not valid.any().item():
                            raise FloatingPointError("No PIT loss passed threshold")
                        loss = torch.where(
                            valid, losses, torch.zeros_like(losses)
                        ).sum() / valid.sum()
                    else:
                        loss = losses.mean()
                if not torch.isfinite(loss).all().item():
                    raise FloatingPointError("Non-finite training loss; stopping safely")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), hp["clip_grad_norm"])
                optimizer.step()
                scheduler.step()
                train_sum += float(loss.detach().item())
                train_count += 1

            model.eval()
            valid_sum = 0.0
            valid_count = 0
            with torch.no_grad():
                for index, batch in enumerate(valid_loader):
                    if max_valid and index >= max_valid:
                        break
                    mix, targets, lengths = make_batch(batch, hp, device, False)
                    with amp:
                        estimates = model(mix)
                        losses = pit_loss_with_lengths(
                            targets, estimates, lengths, hp["loss"]
                        )
                    valid_sum += float(losses.detach().sum().item())
                    valid_count += losses.numel()

            tr = synchronize_average(train_sum, train_count, device)
            va = synchronize_average(valid_sum, valid_count, device)
            if rank == 0:
                elapsed = time.monotonic() - started
                print(f"epoch={epoch} train_loss={tr:.5f} valid_loss={va:.5f} "
                      f"seconds={elapsed:.1f}", flush=True)
                save_checkpoint(last_path, model, optimizer, scheduler, epoch, min(best, va))
                save_alpha_history(model, save_dir, epoch - 1)
                if va < best:
                    save_checkpoint(save_dir / "best.pt", model, optimizer,
                                    scheduler, epoch, va)
                best = min(best, va)
            if world > 1:
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
