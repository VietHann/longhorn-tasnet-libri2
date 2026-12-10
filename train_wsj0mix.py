#!/usr/bin/env/python3

'''
Copied and modified from
https://github.com/speechbrain/speechbrain/blob/develop/recipes/WSJ0Mix/separation/train.py
'''


"""Recipe for training a neural speech separation system on wsjmix the
dataset. The system employs an encoder, a decoder, and a masking network.

To run this recipe, do the following:
> python train.py hparams/sepformer.yaml
> python train.py hparams/dualpath_rnn.yaml
> python train.py hparams/convtasnet.yaml

The experiment file is flexible enough to support different neural
networks. By properly changing the parameter files, you can try
different architectures. The script supports both wsj2mix and
wsj3mix.


Authors
 * Cem Subakan 2020
 * Mirco Ravanelli 2020
 * Samuele Cornell 2020
 * Mirko Bronzi 2020
 * Jianyuan Zhong 2020
"""

import os
import sys
import copy
import math
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data.distributed import DistributedSampler
import torchaudio
import speechbrain as sb
import speechbrain.nnet.schedulers as schedulers
from speechbrain.utils.distributed import run_on_main, if_main_process
from hyperpyyaml import load_hyperpyyaml
import numpy as np
from tqdm import tqdm
import csv
import wandb
import logging
from speechbrain.core import AMPConfig
import warnings
import json
import time
import signal
import subprocess
from utils.training_checkpoint import (atomic_torch_save, load_checkpoint, rng_state, restore_rng_state, resume_epoch_counter)
from utils.validation_metrics import positive_si_snr_from_loss, improves_best_si_snr
from utils.length_aware_loss import pit_loss_with_lengths
from utils.reproducibility import seed_training, seed_dataloader_worker
from utils.audio_crop import crop_aligned
from utils.alpha_history import (
    current_alpha,
    record_checkpoint_alpha,
    record_initial_alpha,
    save_alpha_history,
)
from utils.duration_sampler import DurationGroupedDistributedSampler
from utils.run_metadata import (
    append_metrics_row,
    compute_dataset_fingerprint,
    copy_training_config,
    git_head_sha,
    utc_now_iso,
    write_environment_snapshot,
    write_run_manifest,
)

import pprint
pp = pprint.PrettyPrinter(indent=4)

from speechbrain.utils.logger import format_order_of_magnitude

os.environ['WANDB__SERVICE_WAIT'] = '999999'

logger = logging.getLogger(__name__)

def _ddp_barrier():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

def check_mean_max_grad(parameters):

    # Calculate gradient norm (L2 norm as an example)
    grad_norm = torch.sqrt(sum(p.grad.data.norm(2) ** 2 for p in parameters if p.grad is not None))

    # Calculate maximum gradient
    grad_max = max(p.grad.data.abs().max() for p in parameters if p.grad is not None)

    return grad_norm, grad_max


# Define training procedure
class Separation(sb.Brain):

    def request_github_backup(self, *, force=False):
        if not if_main_process():
            return
        root = getattr(self.hparams, "colab_checkpoint_dir", None)
        if not root:
            return
        now = time.monotonic()
        interval = int(getattr(self.hparams, "github_backup_interval_seconds", 900))
        if not force and now - getattr(self, "_last_github_backup_request", 0) < interval:
            return
        os.makedirs(root, exist_ok=True)
        log_path = os.path.join(root, "github_backup_worker.log")
        try:
            with open(log_path, "a", encoding="utf-8") as log:
                subprocess.Popen(
                    [sys.executable, "scripts/github_backup_worker.py", root],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, close_fds=True,
                )
            self._last_github_backup_request = now
        except OSError as exc:
            logger.warning("Could not launch GitHub backup worker: %s", exc)

    def _artifact_dirs(self):
        dirs = [getattr(self.hparams, "output_folder", None)]
        ckpt_dir = getattr(self.hparams, "colab_checkpoint_dir", None)
        if ckpt_dir and ckpt_dir not in dirs:
            dirs.append(ckpt_dir)
        return [d for d in dirs if d]

    def _update_manifest(self, status="running", **extra):
        if not if_main_process():
            return
        now_mono = time.monotonic()
        elapsed = float(getattr(self, "_base_elapsed_s", 0.0)) + max(
            0.0, now_mono - float(getattr(self, "_session_start_mono", now_mono))
        )
        best_metric = getattr(self, "_best_metric_state", {})
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / 1024**3, 3)
            if torch.cuda.is_available()
            else 0.0
        )
        alpha_val = current_alpha(self.modules.masknet)
        manifest = {
            "run_id": getattr(self.hparams, "experiment_run_id", "ldf-a100-fp32-seed1306-v1"),
            "model_variant": "ldf",
            "repo": "VietHann/longhorn-tasnet-libri2",
            "branch": "colab-a100-lrs2-s-ldf",
            "source_commit": getattr(self, "_source_commit", "unknown"),
            "config_sha256": getattr(self, "_config_sha256", ""),
            "dataset_fingerprint": getattr(self, "_dataset_fingerprint", "unknown"),
            "precision": self.precision,
            "tf32_disabled": not bool(torch.backends.cuda.matmul.allow_tf32),
            "gpu_name": gpu_name,
            "peak_vram_gib": peak_vram,
            "current_epoch": int(self.hparams.epoch_counter.current),
            "total_epochs": int(self.hparams.N_epochs),
            "global_step": int(getattr(self, "global_fit_step", 0)),
            "best_epoch": best_metric.get("epoch"),
            "best_valid_si_snr": best_metric.get("valid_si_snr"),
            "best_alpha": best_metric.get("alpha"),
            "alpha": round(alpha_val, 8) if alpha_val is not None else None,
            "status": status,
            "heartbeat_at": utc_now_iso(),
            "started_at": getattr(self, "_started_at", utc_now_iso()),
            "elapsed_s": round(elapsed, 2),
        }
        manifest.update(extra)
        write_run_manifest(self._artifact_dirs(), manifest)

    def save_full_state(self, *, best=False, final=False, epoch_complete=False):
        """Persist a full training snapshot atomically on the main rank."""
        if not if_main_process():
            return
        root = getattr(self.hparams, "colab_checkpoint_dir", None)
        if not root:
            return
        now_mono = time.monotonic()
        elapsed = float(getattr(self, "_base_elapsed_s", 0.0)) + max(
            0.0, now_mono - float(getattr(self, "_session_start_mono", now_mono))
        )
        model = {name: module.state_dict() for name, module in self.modules.items()}
        scheduler = getattr(self.hparams, "lr_scheduler", None)
        payload = {
            "format_version": 1,
            "run_id": "ldf-a100-fp32-seed1306-v1",
            "model": model,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if hasattr(scheduler, "state_dict") else None,
            "grad_scaler": self.scaler.state_dict() if (self.precision in ("fp16", "bf16")) else None,
            "epoch": int(self.hparams.epoch_counter.current),
            "epoch_complete": bool(epoch_complete),
            "global_step": int(getattr(self, "global_fit_step", 0)),
            "rng": rng_state(),
            "best_metric": getattr(self, "_best_metric_state", None),
            "alpha": current_alpha(self.modules.masknet),
            "resume_granularity": "epoch_boundary; mid_epoch_snapshot_replays_current_epoch",
            "precision": self.precision,
            "source_commit": getattr(self, "_source_commit", "unknown"),
            "dataset_fingerprint": getattr(self, "_dataset_fingerprint", "unknown"),
            "started_at": getattr(self, "_started_at", utc_now_iso()),
            "elapsed_s": elapsed,
            "config_sha256": __import__("hashlib").sha256(open("hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml", "rb").read()).hexdigest(),
        }
        atomic_torch_save(payload, os.path.join(root, "final_checkpoint.pt" if final else "latest_checkpoint.pt"))
        if best:
            atomic_torch_save(payload, os.path.join(root, "best_checkpoint.pt"))
            atomic_torch_save(model, os.path.join(root, "best_model.pt"))
        if final:
            atomic_torch_save(model, os.path.join(root, "final_model.pt"))

    def _restore_full_state(self):
        root = getattr(self.hparams, "colab_checkpoint_dir", None)
        if not root:
            return
        path = os.path.join(root, "latest_checkpoint.pt")
        if not os.path.isfile(path):
            return
        state = load_checkpoint(path, map_location="cpu")
        if state.get("run_id") != "ldf-a100-fp32-seed1306-v1" or state.get("precision") != self.precision:
            raise ValueError("Checkpoint run ID or precision mismatch")
        if state.get("config_sha256") != __import__("hashlib").sha256(open("hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml", "rb").read()).hexdigest():
            raise ValueError("Checkpoint config mismatch")
        for name, module in self.modules.items():
            module.load_state_dict(state["model"][name])
        self.optimizer.load_state_dict(state["optimizer"])
        scheduler = getattr(self.hparams, "lr_scheduler", None)
        if state.get("scheduler") is not None and hasattr(scheduler, "load_state_dict"):
            scheduler.load_state_dict(state["scheduler"])
        if (self.precision in ("fp16", "bf16")) and state.get("grad_scaler") is not None:
            self.scaler.load_state_dict(state["grad_scaler"])
        self.global_fit_step = int(state.get("global_step", 0))
        self._base_elapsed_s = float(state.get("elapsed_s", 0.0))
        if state.get("started_at"):
            self._started_at = state["started_at"]
        if isinstance(state.get("best_metric"), dict):
            self._best_metric_state = state["best_metric"]
        self.hparams.epoch_counter.current = resume_epoch_counter(
            state.get("epoch", 0), bool(state.get("epoch_complete", False))
        )
        restore_rng_state(state["rng"])
        # A mid-epoch snapshot resumes at an epoch boundary and may replay data.
        logger.info("Restored full state at epoch=%s step=%s (%s)", state["epoch"],
                    self.global_fit_step, state["resume_granularity"])


    def _train_loader_specifics(self, dataset, loader_kwargs):
        if (
            self.distributed_launch
            and getattr(self.hparams, "ddp_group_by_duration", False)
            and isinstance(dataset, sb.dataio.dataset.DynamicItemDataset)
            and loader_kwargs.get("batch_size") == 1
            and loader_kwargs.get("sampler") is None
            and loader_kwargs.get("batch_sampler") is None
        ):
            self.train_sampler = DurationGroupedDistributedSampler(
                dataset,
                seed=self.hparams.seed,
                drop_last=loader_kwargs.get("drop_last", False),
            )
            if if_main_process():
                logger.info("Grouping similarly sized utterances across DDP ranks")
            return {**loader_kwargs, "shuffle": False, "sampler": self.train_sampler}
        return super()._train_loader_specifics(dataset, loader_kwargs)

    def train_augment(self, mix, targets, mix_lens):
        # Add speech distortions
        with torch.no_grad():
            if self.hparams.use_speedperturb:
                # Static noisy mixtures may contain a noise component not
                # represented by speech targets; do not silently discard it.
                noise = mix - targets.sum(dim=-1)
                _, targets = self.add_speed_perturb(targets, mix_lens)
                noise = self.hparams.speed_perturb(noise)
                length = min(targets.size(1), noise.size(1))
                targets = targets[:, :length, :]
                mix = targets.sum(dim=-1) + noise[:, :length]

            if self.hparams.use_wavedrop:
                mix = self.hparams.drop_chunk(mix, mix_lens)
                mix = self.hparams.drop_freq(mix)

            if self.hparams.limit_training_signal_len:
                mix, targets, mix_lens = self.cut_signals(mix, targets, mix_lens)

        return mix, targets, mix_lens

    def compute_forward(self, mix, stage):
        """Forward computations from the mixture to the separated signals."""
        # Separation
        mix_w = self.modules.encoder(mix)
        est_mask = self.modules.masknet(mix_w)
        sep_h = mix_w.unsqueeze(0) * est_mask

        # Decoding
        est_source = torch.cat(
            [
                self.modules.decoder(sep_h[i]).unsqueeze(-1)
                for i in range(self.hparams.num_spks)
            ],
            dim=-1,
        )

        # T changed after conv1d in encoder, fix it here
        T_origin = mix.size(1)
        T_est = est_source.size(1)
        if T_origin > T_est:
            est_source = F.pad(est_source, (0, 0, 0, T_origin - T_est))
        else:
            est_source = est_source[:, :T_origin, :] # (B, T, S)

        return est_source

    def compute_objectives(self, predictions, targets, mix=None, lengths=None):
        """Compute a per-utterance PIT loss, ignoring padding in short items."""
        loss = pit_loss_with_lengths(targets, predictions, lengths, self.hparams.loss)

        if mix is not None:
            with torch.no_grad():
                baseline = mix.unsqueeze(-1).expand(-1, -1, self.hparams.num_spks)
                sisnr_baseline = pit_loss_with_lengths(
                    targets, baseline, lengths, self.hparams.loss
                )
                sisnr_i = loss - sisnr_baseline
                nan_mask = ~(torch.isfinite(loss) & torch.isfinite(sisnr_baseline))
                valid_mask = ~nan_mask
                stat_gpu = getattr(self, "_loss_stat_gpu", None)
                if stat_gpu is not None and stat_gpu.device == loss.device:
                    stat_gpu[0] += nan_mask.sum()
                    stat_gpu[1] += loss.masked_fill(nan_mask, 0.0).sum()
                    stat_gpu[2] += sisnr_i.masked_fill(nan_mask, 0.0).sum()
                    stat_gpu[3] += valid_mask.sum()
                else:
                    nan_ratio = nan_mask.sum().item()
                    valid_count = valid_mask.sum().item()
                    self.loss_stat['nan-ratio'] += nan_ratio
                    if valid_count:
                        sisnr_i_mean = sisnr_i[valid_mask].mean()
                        sisnr_mean = loss[valid_mask].mean()
                        self.loss_stat['-si-snr'] += valid_count * sisnr_mean.item()
                        self.loss_stat['-si-snri'] += valid_count * sisnr_i_mean.item()
                        self.count += valid_count

        return loss

    def _finalize_batch_loss(self, loss):
        """Apply threshold filtering and validate finiteness with a single host sync."""
        raw_finite_t = torch.isfinite(loss).all()
        if self.hparams.threshold_byloss:
            th = self.hparams.threshold
            loss = loss[loss > th]
            if loss.nelement() > 0:
                loss = loss.mean()
        else:
            loss = loss.mean()

        if loss.numel() > 0:
            valid_loss = bool(
                (
                    raw_finite_t
                    & torch.isfinite(loss).all()
                    & (loss < self.hparams.loss_upper_lim).all()
                ).item()
            )
        else:
            valid_loss = False
        return loss, valid_loss

    def _dummy_backward_loss(self):
        """Zero, finite loss touching every trainable parameter for DDP hooks.

        A fake loss from NaN predictions can propagate NaN gradients even if
        multiplied by zero. Parameter-based zero gradients avoid that graph.
        All ranks take this branch together after the global validity check.
        """
        return sum(
            (p.float() * 0.0).sum()
            for p in self.modules.parameters() if p.requires_grad
        )

    def fit_batch(self, batch):
        """Trains one batch"""
        amp = AMPConfig.from_name(self.precision)
        use_amp = self.precision in ("fp16", "bf16")
        should_step = (self.step % self.grad_accumulation_factor) == 0

        # Unpacking batch list
        mixture = batch.mix_sig
        targets = [batch.s1_sig, batch.s2_sig]

        if self.hparams.num_spks == 3:
            targets.append(batch.s3_sig)

        # Unpack lists and put tensors in the right device
        mix, mix_lens = mixture
        mix, mix_lens = mix.to(self.device), mix_lens.to(self.device)

        # Convert targets to tensor
        targets = torch.cat(
            [targets[i][0].unsqueeze(-1) for i in range(self.hparams.num_spks)],
            dim=-1,
        ).to(self.device)
    
        with self.no_sync(not should_step):
            if use_amp:
                with torch.autocast(
                    dtype=amp.dtype, device_type=torch.device(self.device).type,
                ):
                    mix, targets, mix_lens = self.train_augment(mix, targets, mix_lens)
                    predictions = self.compute_forward(mix, sb.Stage.TRAIN)

                    if hasattr(self.hparams, 'clip_wav_max'):
                        predictions = torch.clamp(predictions, 
                            min=-self.hparams.clip_wav_max, 
                            max=self.hparams.clip_wav_max
                        )

                    loss = self.compute_objectives(predictions, targets, mix, lengths=mix_lens)
                    loss, valid_loss = self._finalize_batch_loss(loss)
                if dist.is_available() and dist.is_initialized():
                    valid_flag = torch.tensor(int(valid_loss), device=self.device)
                    dist.all_reduce(valid_flag, op=dist.ReduceOp.MIN)
                    valid_loss = bool(valid_flag.item())
                if valid_loss:
                    scaled_loss = self.scaler.scale(
                        loss / self.grad_accumulation_factor
                    )
                    self.check_loss_isfinite(scaled_loss)
                    scaled_loss.backward()
                    self._accum_has_grad = True
                else:
                    self.nonfinite_count += 1
                    logger.info(
                        "infinite loss or empty loss! it happened {} times so far - skipping this batch".format(
                            self.nonfinite_count
                        )
                    )
                    # DDP FIX: backward a zero loss through the graph instead
                    # of skipping backward entirely. In DDP, backward()
                    # triggers gradient all-reduce across ranks. If one rank
                    # skips backward while another calls it, NCCL hangs or
                    # crashes with "illegal memory access".
                    self._accum_invalid = True
                    fake_loss = self.scaler.scale(
                        self._dummy_backward_loss() / self.grad_accumulation_factor
                    )
                    fake_loss.backward()
                    loss = torch.zeros((), device=self.device)
            else:
                mix, targets, mix_lens = self.train_augment(mix, targets, mix_lens)
                predictions = self.compute_forward(mix, sb.Stage.TRAIN)
                loss = self.compute_objectives(predictions, targets, mix, lengths=mix_lens)
                loss, valid_loss = self._finalize_batch_loss(loss)
                if dist.is_available() and dist.is_initialized():
                    valid_flag = torch.tensor(int(valid_loss), device=self.device)
                    dist.all_reduce(valid_flag, op=dist.ReduceOp.MIN)
                    valid_loss = bool(valid_flag.item())
                if valid_loss:
                    (loss / self.grad_accumulation_factor).backward()
                    self._accum_has_grad = True
                else:
                    self.nonfinite_count += 1
                    logger.info(
                        "infinite loss or empty loss! it happened {} times so far - skipping this batch".format(
                            self.nonfinite_count
                        )
                    )
                    # DDP FIX: backward a zero loss through the graph instead
                    # of skipping backward entirely. In DDP, backward()
                    # triggers gradient all-reduce across ranks. If one rank
                    # skips backward while another calls it, NCCL hangs or
                    # crashes with "illegal memory access".
                    self._accum_invalid = True
                    (self._dummy_backward_loss() / self.grad_accumulation_factor).backward()
                    loss = torch.zeros((), device=self.device)

        if should_step:
            if self._accum_has_grad and not self._accum_invalid:
                if use_amp:
                    self.scaler.unscale_(self.optimizer)

                # This also checks for invalid gradients without clipping
                # when the configured limit is negative.
                max_norm = (
                    self.hparams.clip_grad_norm
                    if self.hparams.clip_grad_norm >= 0 else float("inf")
                )
                norm = torch.nn.utils.clip_grad_norm_(
                    self.modules.parameters(), max_norm,
                    error_if_nonfinite=False,
                )
                valid_grads = bool(torch.isfinite(norm).item())
                if dist.is_available() and dist.is_initialized():
                    flag = torch.tensor(int(valid_grads), device=self.device)
                    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                    valid_grads = bool(flag.item())

                if valid_grads:
                    if use_amp:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    if self._using_step_scheduler:
                        self.hparams.lr_scheduler.step()
                    self.global_fit_step += 1
                else:
                    logger.warning("Skipping optimizer step: non-finite gradient on at least one DDP rank")
                    if use_amp and self.scaler.is_enabled():
                        # Keep the GradScaler identical on every rank, even
                        # if only one rank observed the overflow.
                        next_scale = max(1.0, self.scaler.get_scale() / 2)
                        self.scaler.update(new_scale=next_scale)
            self.optimizer.zero_grad(set_to_none=True)
            self._accum_has_grad = False
            self._accum_invalid = False

        interval = float(getattr(self.hparams, "checkpoint_interval_seconds", 300))
        now = time.monotonic()
        if getattr(self.hparams, "colab_checkpoint_dir", None) and should_step and if_main_process() and (now - getattr(self, "_last_full_checkpoint", 0) >= interval
                                  or getattr(self, "_checkpoint_signal", False)):
            record_checkpoint_alpha(
                self.modules.masknet,
                self.hparams.output_folder,
                int(self.hparams.epoch_counter.current),
                int(getattr(self, "global_fit_step", 0)),
            )
            self._update_manifest(status="running")
            self.save_full_state()
            self._last_full_checkpoint = now
            self.request_github_backup()
            if getattr(self, "_checkpoint_signal", False):
                self._checkpoint_signal = False
                raise KeyboardInterrupt("Signal requested safe checkpoint stop")
        return loss.detach().cpu()

    def evaluate_batch(self, batch, stage):
        """Computations needed for validation/test batches"""
        snt_id = batch.id
        mixture = batch.mix_sig
        targets = [batch.s1_sig, batch.s2_sig]
        if self.hparams.num_spks == 3:
            targets.append(batch.s3_sig)

        # Unpack lists and put tensors in the right device
        mix, mix_lens = mixture
        mix, mix_lens = mix.to(self.device), mix_lens.to(self.device)

        # Convert targets to tensor
        targets = torch.cat(
            [targets[i][0].unsqueeze(-1) for i in range(self.hparams.num_spks)],
            dim=-1,
        ).to(self.device)

        with torch.no_grad():
            predictions = self.compute_forward(mix, stage)
            loss = self.compute_objectives(predictions, targets, mix, lengths=mix_lens)
            if stage == sb.Stage.VALID and getattr(self, "_sharded_validation", False):
                finite = torch.isfinite(loss)
                self._validation_loss_sum += torch.where(finite, loss, 0).sum(dtype=torch.float64)
                self._validation_loss_count += finite.sum()

        # Manage audio file saving
        if stage == sb.Stage.TEST and self.hparams.save_audio and if_main_process():
            if hasattr(self.hparams, "n_audio_to_save"):
                if self.hparams.n_audio_to_save > 0:
                    self.save_audio(snt_id[0], mixture, targets, predictions)
                    self.hparams.n_audio_to_save += -1
            else:
                self.save_audio(snt_id[0], mixture, targets, predictions)

        return loss.mean().detach()

    def on_fit_start(self):
        self._compile()
        self._wrap_distributed()
        self.init_optimizers()

        # After DDP wrapping, update checkpointer recoverables to point to
        # the DDP-unwrapped .module so that save/load works correctly.
        if self.checkpointer is not None:
            for name in ["Encoder", "Decoder", "MaskNet"]:
                if name in self.checkpointer.recoverables:
                    self.checkpointer.recoverables[name] = getattr(self.hparams, name)

    def init_optimizers(self):
        if (
            getattr(self, "opt_class", None) is not None
            and getattr(self.opt_class, "func", None) is torch.optim.Adam
            and torch.device(self.device).type == "cuda"
        ):
            self.opt_class.keywords.setdefault("fused", True)
        super().init_optimizers()
        self._accum_has_grad = False
        self._accum_invalid = False
        self._using_step_scheduler = bool(getattr(self.hparams, "use_cosine_schedule", False))
        if self._using_step_scheduler:
            from utils.lr_schedule import make_warmup_cosine_scheduler

            steps_per_epoch = self._estimate_optimizer_steps_per_epoch()
            total_steps = steps_per_epoch * self.hparams.N_epochs
            self.hparams.lr_scheduler = make_warmup_cosine_scheduler(
                self.optimizer,
                warmup_steps=int(getattr(self.hparams, "n_warmup_step", 0)),
                total_steps=total_steps,
                min_factor=float(getattr(self.hparams, "percent_lr", 0.01)),
            )
            if self.checkpointer is not None:
                # Old checkpoints kept the YAML ReduceLROnPlateau object as
                # lr_scheduler, even though training used a different cosine
                # scheduler. A versioned key avoids restoring incompatible
                # scheduler state; optimizer state is still recovered.
                self.checkpointer.recoverables.pop("lr_scheduler", None)
                self.checkpointer.optional_recoverables.pop("lr_scheduler", None)
                self.checkpointer.add_recoverable(
                    "step_scheduler_v2", self.hparams.lr_scheduler, optional_load=True
                )

        if self.checkpointer is not None:
            self.checkpointer.recover_if_possible()

        self._restore_full_state()
        self._last_full_checkpoint = time.monotonic()
        self._last_github_backup_request = time.monotonic()
        self._session_start_mono = time.monotonic()
        if not hasattr(self, "_started_at"):
            self._started_at = utc_now_iso()
        if not hasattr(self, "_base_elapsed_s"):
            self._base_elapsed_s = 0.0
        if not hasattr(self, "_best_metric_state"):
            self._best_metric_state = {}
        if if_main_process():
            repo_root = os.path.dirname(os.path.abspath(__file__))
            self._source_commit = git_head_sha(repo_root)
            self._dataset_fingerprint = compute_dataset_fingerprint(
                self.hparams.data_folder, int(self.hparams.sample_rate)
            )
            cfg_path = getattr(self.hparams, "_hparams_file_path", "hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml")
            if os.path.isfile(cfg_path):
                self._config_sha256 = copy_training_config(cfg_path, self._artifact_dirs())
            write_environment_snapshot(self._artifact_dirs(), repo_root)
            best_path = os.path.join(
                getattr(self.hparams, "colab_checkpoint_dir", self.hparams.save_folder),
                "best_metric.json",
            )
            if os.path.isfile(best_path):
                try:
                    with open(best_path, encoding="utf-8") as stream:
                        self._best_metric_state = json.load(stream)
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            record_initial_alpha(self.modules.masknet, self.hparams.output_folder)

        self.global_fit_step = self._infer_optimizer_step()
        self._update_manifest(status="running")
        if self._using_step_scheduler:
            scheduler = self.hparams.lr_scheduler
            if scheduler.last_epoch != self.global_fit_step:
                # Legacy checkpoints lack step_scheduler_v2. Recover its
                # position from the persisted Adam step counter.
                logger.warning(
                    "Restoring LR schedule at optimizer step %s (scheduler was %s)",
                    self.global_fit_step, scheduler.last_epoch,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    scheduler.step(self.global_fit_step)
            logger.info("Warmup + cosine schedule, step=%d", self.global_fit_step)

    def _infer_optimizer_step(self):
        max_step = 0
        for state in self.optimizer.state.values():
            step = state.get("step")
            if step is None:
                continue
            if torch.is_tensor(step):
                step = int(step.item())
            else:
                step = int(step)
            max_step = max(max_step, step)
        return max_step

    def _estimate_optimizer_steps_per_epoch(self):
        train_data_path = getattr(self.hparams, "train_data", None)
        if train_data_path is None or not os.path.isfile(train_data_path):
            logger.warning(
                "Cannot estimate steps/epoch from train_data; fallback to 1."
            )
            return 1

        with open(train_data_path, "r", encoding="utf-8") as fin:
            n_examples = max(0, sum(1 for _ in fin) - 1)

        if n_examples == 0:
            logger.warning("train_data CSV is empty; fallback to 1 step/epoch.")
            return 1

        if torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
        else:
            world_size = 1

        local_batch_size = self.hparams.batch_size
        drop_last = self.hparams.dataloader_opts.get("drop_last", False)
        samples_per_rank = (
            n_examples // world_size if drop_last else math.ceil(n_examples / world_size)
        )
        local_batches = (
            samples_per_rank // local_batch_size
            if drop_last else math.ceil(samples_per_rank / local_batch_size)
        )
        optimizer_steps = max(
            1, math.ceil(local_batches / self.grad_accumulation_factor)
        )
        print(
            "Estimated optimizer steps/epoch: "
            f"{optimizer_steps} (examples={n_examples}, world_size={world_size}, "
            f"local_batch={local_batch_size}, grad_accum={self.grad_accumulation_factor})."
        )
        return optimizer_steps

    def on_stage_start(self, stage, epoch=None):
        if stage == sb.Stage.TRAIN:
            self._train_stage_start_mono = time.monotonic()
        self.loss_stat = {
            'nan-ratio': 0.0,
            '-si-snr': 0.0,
            '-si-snri': 0.0,
        }
        self.count = 0
        self._loss_stat_gpu = torch.zeros(4, dtype=torch.float64, device=self.device)
        if stage == sb.Stage.VALID and getattr(self, "_sharded_validation", False):
            self._validation_loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
            self._validation_loss_count = torch.zeros((), dtype=torch.int64, device=self.device)

    def on_stage_end(self, stage, stage_loss, epoch):
        """Gets called at the end of a epoch."""
        stat_gpu = getattr(self, "_loss_stat_gpu", None)
        if stat_gpu is not None:
            s_vals = stat_gpu.tolist()
            self.loss_stat["nan-ratio"] += s_vals[0]
            self.loss_stat["-si-snr"] += s_vals[1]
            self.loss_stat["-si-snri"] += s_vals[2]
            self.count += int(s_vals[3])
            self._loss_stat_gpu = None
        # All-reduce stats across DDP ranks so all ranks have identical stage_stats.
        # All ranks participate, including ranks with zero valid samples.
        if dist.is_available() and dist.is_initialized():
            values = torch.tensor(
                [self.loss_stat["nan-ratio"], self.loss_stat["-si-snr"],
                 self.loss_stat["-si-snri"], self.count],
                dtype=torch.float64, device=self.device,
            )
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
            self.loss_stat = dict(zip(
                ("nan-ratio", "-si-snr", "-si-snri"), values[:3].tolist()
            ))
            self.count = int(values[3].item())
        if stage == sb.Stage.VALID and getattr(self, "_sharded_validation", False):
            loss_stats = torch.stack((self._validation_loss_sum, self._validation_loss_count))
            dist.all_reduce(loss_stats, op=dist.ReduceOp.SUM)
            stage_loss = (loss_stats[0] / loss_stats[1].clamp_min(1)).item()
        self.count = max(1, self.count)

        # Compute/store important stats
        raw_stats = {
            "loss": float(stage_loss),
            "nan-ratio": float(self.loss_stat["nan-ratio"] / self.count),
            "-si-snr": float(self.loss_stat["-si-snr"] / self.count),
            "-si-snri": float(self.loss_stat["-si-snri"] / self.count),
        }
        stage_stats = {"loss": round(stage_loss, 2)}
        for key in self.loss_stat.keys():
            stage_stats[key] = round(
                float(self.loss_stat[key] / self.count), 2
            )

        if stage == sb.Stage.TRAIN:
            self.train_raw_stats = copy.deepcopy(raw_stats)
            self.train_epoch_time_s = round(
                max(0.0, time.monotonic() - getattr(self, "_train_stage_start_mono", time.monotonic())),
                2,
            )
            self.train_stats = copy.deepcopy(stage_stats)
            if if_main_process():
                print(f'Epoch {str(epoch)} TRAIN:')
                pp.pprint(stage_stats)

        # Perform end-of-iteration things, like annealing, logging, etc.
        if stage == sb.Stage.VALID:

            # ReduceLROnPlateau
            if isinstance(
                self.hparams.lr_scheduler, schedulers.ReduceLROnPlateau
            ):
                current_lr, next_lr = self.hparams.lr_scheduler(
                    [self.optimizer], epoch, stage_loss
                )
                schedulers.update_learning_rate(self.optimizer, next_lr)

            # IntervalScheduler
            elif isinstance(
                self.hparams.lr_scheduler, schedulers.IntervalScheduler
            ):
                current_lr, next_lr = self.hparams.lr_scheduler(
                    self.optimizer
                )
                print(self.optimizer.param_groups[0]["lr"])

            else:
                # no change
                current_lr = self.optimizer.param_groups[0]["lr"]

            # save_and_keep_only MUST be called by ALL ranks because it
            # contains collective operations (ddp_broadcast, ddp_barrier).
            # Placing it inside if_main_process() causes a DDP deadlock.
            self.checkpointer.save_and_keep_only(
                meta={"-si-snr": stage_stats["-si-snr"]}, min_keys=["-si-snr"],
            )

            if if_main_process():
                save_alpha_history(
                    self.modules.masknet, self.hparams.output_folder, epoch - 1,
                    global_step=self.global_fit_step
                )

            if getattr(self.hparams, "colab_checkpoint_dir", None) and if_main_process():
                self.save_full_state(epoch_complete=True)
                best_path = os.path.join(
                    getattr(self.hparams, "colab_checkpoint_dir", self.hparams.save_folder),
                    "best_metric.json",
                )
                previous = float("-inf")
                if os.path.isfile(best_path):
                    try:
                        with open(best_path, encoding="utf-8") as stream:
                            previous = float(json.load(stream)["valid_si_snr"])
                    except (OSError, ValueError, KeyError, json.JSONDecodeError):
                        pass
                # The recipe statistic is the negative SI-SNR loss; persist
                # the positive metric and choose its maximum for best weights.
                current = positive_si_snr_from_loss(raw_stats["-si-snr"])
                alpha_now = current_alpha(self.modules.masknet)
                if improves_best_si_snr(current, previous):
                    os.makedirs(os.path.dirname(best_path), exist_ok=True)
                    temp_metric = best_path + ".tmp"
                    best_payload = {
                        "valid_si_snr": round(current, 6),
                        "epoch": int(epoch),
                        "global_step": int(getattr(self, "global_fit_step", 0)),
                        "alpha": round(alpha_now, 8) if alpha_now is not None else None,
                        "updated_at": utc_now_iso(),
                    }
                    self._best_metric_state = best_payload
                    with open(temp_metric, "w", encoding="utf-8") as stream:
                        json.dump(best_payload, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    self.save_full_state(best=True, epoch_complete=True)
                    os.replace(temp_metric, best_path)
                    self.request_github_backup(force=True)
                train_raw = getattr(self, "train_raw_stats", {})
                now_mono = time.monotonic()
                elapsed = float(getattr(self, "_base_elapsed_s", 0.0)) + max(
                    0.0, now_mono - float(getattr(self, "_session_start_mono", now_mono))
                )
                peak_vram = (
                    round(torch.cuda.max_memory_allocated() / 1024**3, 3)
                    if torch.cuda.is_available()
                    else 0.0
                )
                gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
                append_metrics_row(
                    self._artifact_dirs(),
                    {
                        "epoch": int(epoch),
                        "global_step": int(getattr(self, "global_fit_step", 0)),
                        "lr": f"{float(current_lr):.10g}",
                        "train_loss": f"{train_raw.get('loss', '')}",
                        "train_si_snr": f"{-train_raw['-si-snr']:.6f}" if "-si-snr" in train_raw else "",
                        "train_si_snri": f"{-train_raw['-si-snri']:.6f}" if "-si-snri" in train_raw else "",
                        "valid_loss": f"{raw_stats['loss']:.6f}",
                        "valid_si_snr": f"{positive_si_snr_from_loss(raw_stats['-si-snr']):.6f}",
                        "valid_si_snri": f"{positive_si_snr_from_loss(raw_stats['-si-snri']):.6f}",
                        "nan_ratio": f"{raw_stats['nan-ratio']:.6f}",
                        "epoch_time_s": getattr(self, "train_epoch_time_s", ""),
                        "elapsed_s": round(elapsed, 2),
                        "peak_vram_gib": peak_vram,
                        "gpu_name": gpu_name,
                        "alpha": f"{alpha_now:.8f}" if alpha_now is not None else "",
                        "timestamp": utc_now_iso(),
                    },
                )
                self._update_manifest(status="running", last_epoch_metrics={
                    "epoch": int(epoch),
                    "lr": float(current_lr),
                    "train_loss": round(float(train_raw.get("loss", 0.0)), 6),
                    "valid_loss": round(raw_stats["loss"], 6),
                    "valid_si_snr": round(positive_si_snr_from_loss(raw_stats["-si-snr"]), 6),
                    "valid_si_snri": round(positive_si_snr_from_loss(raw_stats["-si-snri"]), 6),
                })
            self.request_github_backup()


            # SpeechBrain loggers can broadcast after writing on the main rank.
            self.hparams.train_logger.log_stats(
                stats_meta={"epoch": epoch, "lr": current_lr},
                train_stats=self.train_stats,
                valid_stats=stage_stats,
            )

            if if_main_process():
                print(f'Epoch {str(epoch)} VALID:')
                pp.pprint(stage_stats)

        elif stage == sb.Stage.TEST:
            self.hparams.train_logger.log_stats(
                stats_meta={"Epoch loaded": self.hparams.epoch_counter.current},
                test_stats=stage_stats,
            )

            if if_main_process():
                print('TEST:')
                pp.pprint(stage_stats)


    def add_speed_perturb(self, targets, targ_lens):
        """Adds speed perturbation and random_shift to the input signals"""

        min_len = -1
        recombine = False

        if self.hparams.use_speedperturb or self.hparams.use_rand_shift:
            # Performing speed change (independently on each source)
            new_targets = []
            recombine = True

            for i in range(targets.shape[-1]):
                new_target = (
                    self.hparams.speed_perturb(targets[:, :, i])
                    if self.hparams.use_speedperturb else targets[:, :, i]
                )
                new_targets.append(new_target)
                if i == 0:
                    min_len = new_target.shape[-1]
                else:
                    if new_target.shape[-1] < min_len:
                        min_len = new_target.shape[-1]

            if self.hparams.use_rand_shift:
                # Performing random_shift (independently on each source)
                recombine = True
                for i in range(targets.shape[-1]):
                    rand_shift = torch.randint(
                        self.hparams.min_shift, self.hparams.max_shift, (1,)
                    )
                    new_targets[i] = new_targets[i].to(self.device)
                    new_targets[i] = torch.roll(
                        new_targets[i], shifts=(rand_shift[0],), dims=1
                    )

            # Re-combination
            if recombine:
                if self.hparams.use_speedperturb:
                    targets = torch.zeros(
                        targets.shape[0],
                        min_len,
                        targets.shape[-1],
                        device=targets.device,
                        dtype=targets.dtype,
                    )
                for i, new_target in enumerate(new_targets):
                    targets[:, :, i] = new_targets[i][:, 0:min_len]

        mix = targets.sum(-1)
        return mix, targets

    def cut_signals(self, mixture, targets, mix_lens):
        """Crop aligned mixture/sources while respecting padded utterances."""
        return crop_aligned(
            mixture, targets, mix_lens, int(self.hparams.training_signal_len)
        )

    def reset_layer_recursively(self, layer):
        """Reinitializes the parameters of the neural networks"""
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()
        for child_layer in layer.children():
            if layer != child_layer:
                self.reset_layer_recursively(child_layer)

    def save_results(self, test_data):
        """This script computes the SDR and SI-SNR metrics and saves
        them into a csv file"""

        # This package is required for SDR computation
        from mir_eval.separation import bss_eval_sources

        # Create folders where to store audio
        save_file = os.path.join(self.hparams.output_folder, "test_results.csv")

        # Variable init
        all_sdrs = []
        all_sdrs_i = []
        all_sisnrs = []
        all_sisnrs_i = []
        csv_columns = ["snt_id", "sdr", "sdr_i", "si-snr", "si-snr_i"]

        test_loader = sb.dataio.dataloader.make_dataloader(
            test_data, batch_size=1
        )

        with open(save_file, "w") as results_csv:
            writer = csv.DictWriter(results_csv, fieldnames=csv_columns)
            writer.writeheader()

            # Loop over all test sentence
            with tqdm(test_loader, dynamic_ncols=True) as t:
                for i, batch in enumerate(t):

                    # Apply Separation
                    mix, mix_len = batch.mix_sig
                    snt_id = batch.id
                    targets = [batch.s1_sig, batch.s2_sig]
                    if self.hparams.num_spks == 3:
                        targets.append(batch.s3_sig)

                    mix, mix_len = mix.to(self.device), mix_len.to(self.device)

                    # Convert targets to tensor
                    targets = torch.cat(
                        [targets[i][0].unsqueeze(-1) for i in range(self.hparams.num_spks)],
                        dim=-1,
                    ).to(self.device)

                    with torch.no_grad():
                        predictions = self.compute_forward(mix, sb.Stage.TEST)

                    # Compute SI-SNR
                    sisnr = self.compute_objectives(predictions, targets)

                    # Compute SI-SNR improvement
                    mixture_signal = torch.stack(
                        [mix] * self.hparams.num_spks, dim=-1
                    )
                    mixture_signal = mixture_signal.to(targets.device)
                    sisnr_baseline = self.compute_objectives(
                        mixture_signal, targets
                    )
                    sisnr_i = sisnr - sisnr_baseline

                    # Loss returns negative SI-SNR (lower = better).
                    # The stat key '-si-snr' already stored positive SI-SNR from compute_objectives.
                    # In CSV we write SI-SNR as positive values (improvement = positive delta).
                    sisnr_value = -sisnr.mean().item()
                    sisnr_i_value = -sisnr_i.mean().item()

                    # Compute SDR
                    sdr, _, _, _ = bss_eval_sources(
                        targets[0].t().cpu().numpy(),
                        predictions[0].t().detach().cpu().numpy(),
                    )

                    sdr_baseline, _, _, _ = bss_eval_sources(
                        targets[0].t().cpu().numpy(),
                        mixture_signal[0].t().detach().cpu().numpy(),
                    )

                    sdr_i = sdr.mean() - sdr_baseline.mean()

                    # Saving on a csv file
                    row = {
                        "snt_id": snt_id[0],
                        "sdr": sdr.mean(),
                        "sdr_i": sdr_i,
                        "si-snr": sisnr_value,
                        "si-snr_i": sisnr_i_value,
                    }
                    writer.writerow(row)

                    # Metric Accumulation
                    all_sdrs.append(sdr.mean())
                    all_sdrs_i.append(sdr_i.mean())
                    all_sisnrs.append(sisnr_value)
                    all_sisnrs_i.append(sisnr_i_value)

                row = {
                    "snt_id": "avg",
                    "sdr": np.array(all_sdrs).mean(),
                    "sdr_i": np.array(all_sdrs_i).mean(),
                    "si-snr": np.array(all_sisnrs).mean(),
                    "si-snr_i": np.array(all_sisnrs_i).mean(),
                }
                writer.writerow(row)

        logger.info("Mean SISNR is {}".format(np.array(all_sisnrs).mean()))
        logger.info("Mean SISNRi is {}".format(np.array(all_sisnrs_i).mean()))
        logger.info("Mean SDR is {}".format(np.array(all_sdrs).mean()))
        logger.info("Mean SDRi is {}".format(np.array(all_sdrs_i).mean()))
        eval_copy = os.path.join(self.hparams.output_folder, "evaluation_results.csv")
        raw_bytes = open(save_file, "rb").read()
        with open(eval_copy, "wb") as dst:
            dst.write(raw_bytes)
        ckpt_dir = getattr(self.hparams, "colab_checkpoint_dir", None)
        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)
            for fname in ("test_results.csv", "evaluation_results.csv"):
                with open(os.path.join(ckpt_dir, fname), "wb") as dst:
                    dst.write(raw_bytes)
        self._update_manifest(
            status="completed",
            test_metrics={
                "si_snr": round(float(np.array(all_sisnrs).mean()), 6),
                "si_snri": round(float(np.array(all_sisnrs_i).mean()), 6),
                "sdr": round(float(np.array(all_sdrs).mean()), 6),
                "sdr_i": round(float(np.array(all_sdrs_i).mean()), 6),
            },
        )
        self.request_github_backup(force=True)

    def save_audio(self, snt_id, mixture, targets, predictions):
        "saves the test audio (mixture, targets, and estimated sources) on disk"

        # Create outout folder
        save_path = os.path.join(self.hparams.save_folder, "audio_results")
        if not os.path.exists(save_path):
            os.mkdir(save_path)

        for ns in range(self.hparams.num_spks):

            # Estimated source
            signal = predictions[0, :, ns]
            signal = signal / signal.abs().max().clamp_min(1e-8)
            save_file = os.path.join(
                save_path, "item{}_source{}hat.wav".format(snt_id, ns + 1)
            )
            torchaudio.save(
                save_file, signal.unsqueeze(0).cpu(), self.hparams.sample_rate
            )

            # Original source
            signal = targets[0, :, ns]
            signal = signal / signal.abs().max().clamp_min(1e-8)
            save_file = os.path.join(
                save_path, "item{}_source{}.wav".format(snt_id, ns + 1)
            )
            torchaudio.save(
                save_file, signal.unsqueeze(0).cpu(), self.hparams.sample_rate
            )

        # Mixture
        signal = mixture[0][0, :]
        signal = signal / signal.abs().max().clamp_min(1e-8)
        save_file = os.path.join(save_path, "item{}_mix.wav".format(snt_id))
        torchaudio.save(
            save_file, signal.unsqueeze(0).cpu(), self.hparams.sample_rate
        )


def dataio_prep(hparams):
    """Creates data processing pipeline"""

    # 1. Define datasets
    train_data = sb.dataio.dataset.DynamicItemDataset.from_csv(
        csv_path=hparams["train_data"],
        replacements={"data_root": hparams["data_folder"]},
    )

    valid_data = sb.dataio.dataset.DynamicItemDataset.from_csv(
        csv_path=hparams["valid_data"],
        replacements={"data_root": hparams["data_folder"]},
    )

    test_data = sb.dataio.dataset.DynamicItemDataset.from_csv(
        csv_path=hparams["test_data"],
        replacements={"data_root": hparams["data_folder"]},
    )

    datasets = [train_data, valid_data, test_data]

    # 2. Provide audio pipelines

    @sb.utils.data_pipeline.takes("mix_wav")
    @sb.utils.data_pipeline.provides("mix_sig")
    def audio_pipeline_mix(mix_wav):
        mix_sig = sb.dataio.dataio.read_audio(mix_wav)
        return mix_sig

    @sb.utils.data_pipeline.takes("s1_wav")
    @sb.utils.data_pipeline.provides("s1_sig")
    def audio_pipeline_s1(s1_wav):
        s1_sig = sb.dataio.dataio.read_audio(s1_wav)
        return s1_sig

    @sb.utils.data_pipeline.takes("s2_wav")
    @sb.utils.data_pipeline.provides("s2_sig")
    def audio_pipeline_s2(s2_wav):
        s2_sig = sb.dataio.dataio.read_audio(s2_wav)
        return s2_sig

    if hparams["num_spks"] == 3:

        @sb.utils.data_pipeline.takes("s3_wav")
        @sb.utils.data_pipeline.provides("s3_sig")
        def audio_pipeline_s3(s3_wav):
            s3_sig = sb.dataio.dataio.read_audio(s3_wav)
            return s3_sig

    sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline_mix)
    sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline_s1)
    sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline_s2)
    if hparams["num_spks"] == 3:
        sb.dataio.dataset.add_dynamic_item(datasets, audio_pipeline_s3)
        sb.dataio.dataset.set_output_keys(
            datasets, ["id", "mix_sig", "s1_sig", "s2_sig", "s3_sig"]
        )
    else:
        sb.dataio.dataset.set_output_keys(
            datasets, ["id", "mix_sig", "s1_sig", "s2_sig"]
        )

    return train_data, valid_data, test_data


def _patch_checkpointer_optional_recoverables(checkpointer):
    """YAML ``!new:...Checkpointer`` with a ``recoverables`` dict only updates
    ``recoverables``; ``optional_recoverables`` stays empty. On missing
    ``.ckpt`` files, SpeechBrain then does ``optional_recoverables[name]`` and
    raises KeyError. Fill defaults and mark ``counter`` / ``lr_scheduler`` as
    optional so eval can load partial checkpoints (weights only)."""
    if checkpointer is None:
        return
    for name in checkpointer.recoverables:
        if name not in checkpointer.optional_recoverables:
            checkpointer.optional_recoverables[name] = False
    for name in ("counter", "lr_scheduler"):
        if name in checkpointer.recoverables:
            checkpointer.optional_recoverables[name] = True


if __name__ == "__main__":

    # Load hyperparameters file with command-line overrides
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])
    with open(hparams_file) as fin:
        hparams = load_hyperpyyaml(fin, overrides)
    hparams["_hparams_file_path"] = os.path.abspath(hparams_file)

    if hparams.get('strict_fp32', False):
        if hparams.get('precision') != 'fp32' or hparams.get('grad_accumulation_factor') != 2:
            raise ValueError('Expected strict FP32 and gradient accumulation 2')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        run_opts['precision'] = 'fp32'
        run_opts['grad_accumulation_factor'] = 2

    # Backward-compatible precision normalization for old configs
    # where precision was stored as boolean.
    if isinstance(hparams.get("precision"), bool):
        hparams["precision"] = "bf16" if hparams["precision"] else "fp32"
        logger.warning(
            "Boolean precision in hparams is deprecated. Mapped to %s.",
            hparams["precision"],
        )

    _patch_checkpointer_optional_recoverables(hparams.get("checkpointer"))

    # Model modules are created by HyperPyYAML before this step, using
    # the same base seed on every rank for identical initial parameters.
    sb.utils.distributed.ddp_init_group(run_opts)
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    effective_seed = seed_training(hparams.get("seed", 0), rank)
    hparams["dataloader_opts"].setdefault("worker_init_fn", seed_dataloader_worker)
    logger.info("Training RNG seed: %d (rank %d)", effective_seed, rank)

    # Create experiment directory
    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    # Check if wsj0_tr is set with dynamic mixing
    if hparams["dynamic_mixing"] and not os.path.exists(
        hparams["base_folder_dm"]
    ):
        raise ValueError(
            "Please, specify a valid base_folder_dm folder when using dynamic mixing"
        )

    # Select the dataset preparation explicitly (old YAMLs can be inferred
    # from their CSV names for backward compatibility).
    dataset_type = hparams.get("dataset_type")
    if not dataset_type:
        csv_name = os.path.basename(hparams["train_data"]).lower()
        dataset_type = "librimix" if csv_name.startswith(("libri2mix_", "libri3mix_")) else "lrs2"
    if dataset_type == "librimix":
        from utils.prepare_data_libri import prepare_wsjmix
        expected_prefix = "libri{}mix_".format(hparams["num_spks"])
        csv_name = os.path.basename(hparams["train_data"])
        if not csv_name.startswith(expected_prefix):
            raise ValueError("Unexpected LibriMix train CSV: " + csv_name)
        train_split = csv_name[len(expected_prefix):].removesuffix(".csv")
        prep_kwargs = {"train_split": train_split,
                       "librimix_addnoise": hparams.get("librimix_addnoise", False)}
    elif dataset_type == "lrs2":
        from utils.prepare_data import prepare_wsjmix
        prep_kwargs = {}
    else:
        raise ValueError("Unsupported dataset_type: " + str(dataset_type))

    run_on_main(
        prepare_wsjmix,
        kwargs={
            "datapath": hparams["data_folder"],
            "savepath": hparams["save_folder"],
            "n_spks": hparams["num_spks"],
            "skip_prep": hparams["skip_prep"],
            "fs": hparams["sample_rate"],
            **prep_kwargs,
        },
    )
    for key in ("train_data", "valid_data", "test_data"):
        if not os.path.isfile(hparams[key]):
            raise FileNotFoundError(
                f"{key} CSV not found: {hparams[key]}. "
                "Check dataset_type, dataset layout, skip_prep and train_split."
            )

    # Create dataset objects
    if hparams["dynamic_mixing"]:
        from utils.dynamic_mixing import dynamic_mix_data_prep

        # if the base_folder for dm is not processed, preprocess them
        if "processed" not in hparams["base_folder_dm"]:
            # if the processed folder already exists we just use it otherwise we do the preprocessing
            if not os.path.exists(
                os.path.normpath(hparams["base_folder_dm"]) + "_processed"
            ):
                from utils.preprocess_dynamic_mixing import resample_folder

                print("Resampling the base folder")
                run_on_main(
                    resample_folder,
                    kwargs={
                        "input_folder": hparams["base_folder_dm"],
                        "output_folder": os.path.normpath(
                            hparams["base_folder_dm"]
                        )
                        + "_processed",
                        "fs": hparams["sample_rate"],
                        "regex": "**/*.wav",
                    },
                )
                # adjust the base_folder_dm path
                hparams["base_folder_dm"] = (
                    os.path.normpath(hparams["base_folder_dm"]) + "_processed"
                )
            else:
                print(
                    "Using the existing processed folder on the same directory as base_folder_dm"
                )
                hparams["base_folder_dm"] = (
                    os.path.normpath(hparams["base_folder_dm"]) + "_processed"
                )

        # Colleting the hparams for dynamic batching
        dm_hparams = {
            "train_data": hparams["train_data"],
            "data_folder": hparams["data_folder"],
            "base_folder_dm": hparams["base_folder_dm"],
            "sample_rate": hparams["sample_rate"],
            "num_spks": hparams["num_spks"],
            "training_signal_len": hparams["training_signal_len"],
            "dataset_type": dataset_type,
            "dataloader_opts": hparams["dataloader_opts"],
        }
        train_data = dynamic_mix_data_prep(dm_hparams)
        _, valid_data, test_data = dataio_prep(hparams)
    else:
        train_data, valid_data, test_data = dataio_prep(hparams)

    # Initialize wandb (only call wandb.finish() if init succeeded)
    hparams["_wandb_active"] = False
    if hparams["use_wandb"] and if_main_process():
        try:
            hparams["train_logger"] = hparams["wandb_logger"]()
            hparams["_wandb_active"] = True
        except Exception as e:
            logging.warning(
                "WandB init failed (%s); continuing with FileTrainLogger from hparams.",
                e,
            )

    # Load pretrained model if pretrained_separator is present in the yaml
    if "pretrained_separator" in hparams:
        run_on_main(hparams["pretrained_separator"].collect_files)
        hparams["pretrained_separator"].load_collected()

    # Brain class initialization
    separator = Separation(
        modules=hparams["modules"],
        opt_class=hparams["optimizer"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=hparams["checkpointer"],
    )

    if hparams.get("colab_checkpoint_dir"):
        if dist.is_initialized() and dist.get_world_size() > 1:
            raise ValueError("Colab full-state checkpoints currently support one GPU only")
        def request_checkpoint(signum, frame):
            separator._checkpoint_signal = True
        signal.signal(signal.SIGTERM, request_checkpoint)
        signal.signal(signal.SIGINT, request_checkpoint)

    # re-initialize the parameters if we don't use a pretrained model
    if "pretrained_separator" not in hparams:
        for module in separator.modules.values():
            separator.reset_layer_recursively(module)

        from modules.mamba_blocks import MambaBlocksSequential
        for module in separator.modules.values():
            for m in module.modules():
                if isinstance(m, MambaBlocksSequential):
                    m.reinitialize()

    # Training
    if not hparams['eval_only']:
        # Keep a full utterance per validation batch. Only shard when every
        # rank can execute the same number of DDP forwards without duplicates.
        valid_loader_kwargs = {
            **hparams["dataloader_opts"], "batch_size": 1, "drop_last": False
        }
        if hparams.get("ddp_shard_validation", False) and dist.is_initialized():
            world_size = dist.get_world_size()
            if world_size > 1 and len(valid_data) % world_size == 0:
                valid_sampler = DistributedSampler(valid_data, shuffle=False)
                valid_loader_kwargs.update(sampler=valid_sampler, shuffle=False)
                separator._sharded_validation = True
                if if_main_process():
                    logger.info(
                        "Sharding validation across %d ranks (%d samples each)",
                        world_size, len(valid_sampler),
                    )
            elif world_size > 1 and if_main_process():
                logger.info("Validation has uneven shards; evaluating the complete dev set on each rank")
        try:
            separator.fit(
                separator.hparams.epoch_counter,
                train_data,
                valid_data,
                train_loader_kwargs=hparams["dataloader_opts"],
                valid_loader_kwargs=valid_loader_kwargs,
            )
        except KeyboardInterrupt:
            if not hparams.get("colab_checkpoint_dir"):
                raise
            separator._update_manifest(status="stopped")
            separator.request_github_backup(force=True)
            logger.warning("Training interrupted; resume from latest checkpoint")
            raise SystemExit(130)
        else:
            if hparams.get("colab_checkpoint_dir"):
                separator._update_manifest(status="completed")
                separator.save_full_state(final=True, epoch_complete=True)
                separator.request_github_backup(force=True)

    # Eval (all ranks participate in separator.evaluate for DDP consistency)
    separator.evaluate(test_data, min_key="-si-snr")

    # Keep ranks in sync before and after main-process-only heavy I/O.
    _ddp_barrier()
    if if_main_process():
        separator.save_results(test_data)
    _ddp_barrier()

    if hparams.get("_wandb_active") and if_main_process():
        wandb.finish()
