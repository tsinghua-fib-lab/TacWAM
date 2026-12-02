"""Accelerate training for SAF pretraining and TacWAM joint training."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR

from .utils.logging_config import get_logger

logger = get_logger(__name__)


def seed_worker(worker_id):
    import random
    import numpy as np

    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def _optimizer_param_groups(parameters, max_elements=50_000_000):
    """Partition parameters into bounded groups for ZeRO gradient flattening."""
    groups, current, elements = [], [], 0
    for parameter in parameters:
        if current and elements + parameter.numel() > max_elements:
            groups.append({"params": current})
            current, elements = [], 0
        current.append(parameter)
        elements += parameter.numel()
    if current:
        groups.append({"params": current})
    return groups


class Trainer:
    def __init__(self, model, dataset, cfg, accelerator=None):
        self.cfg = cfg
        self.accelerator = accelerator or Accelerator(
            gradient_accumulation_steps=int(cfg.gradient_accumulation_steps),
            mixed_precision=str(cfg.mixed_precision),
            step_scheduler_with_optimizer=False,
            dataloader_config=DataLoaderConfiguration(
                use_seedable_sampler=True, data_seed=int(cfg.seed)
            ),
        )
        if len(dataset) == 0:
            raise ValueError("Training dataset has no valid samples.")
        lengths = self.accelerator.gather(
            torch.tensor([len(dataset)], device=self.accelerator.device)
        )
        if not torch.all(lengths == lengths[0]):
            raise ValueError(f"Dataset lengths differ across ranks: {lengths.tolist()}")
        model.configure_training()
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            _optimizer_param_groups(parameters),
            lr=float(cfg.learning_rate),
            weight_decay=float(cfg.weight_decay),
            betas=(0.9, 0.95),
            # Bound temporary memory for large ZeRO optimizer partitions.
            foreach=False,
            fused=self.accelerator.device.type == "cuda",
        )
        if isinstance(dataset, DataLoader):
            loader = dataset
            if loader.batch_size is not None and loader.batch_size != int(cfg.batch_size):
                raise ValueError(
                    "Custom DataLoader batch_size must match the per-GPU batch_size in the training config."
                )
        else:
            loader = DataLoader(
                dataset,
                batch_size=int(cfg.batch_size),
                shuffle=True,
                num_workers=int(cfg.num_workers),
                worker_init_fn=seed_worker,
                pin_memory=self.accelerator.device.type == "cuda",
                generator=torch.Generator().manual_seed(int(cfg.seed)),
            )
        world_batches = math.ceil(len(loader) / self.accelerator.num_processes)
        steps_per_epoch = math.ceil(world_batches / int(cfg.gradient_accumulation_steps))
        self.max_steps = (
            int(cfg.max_steps)
            if cfg.max_steps is not None
            else steps_per_epoch * int(cfg.num_epochs)
        )
        if self.max_steps < 1:
            raise ValueError("Training must contain at least one optimizer update.")
        if cfg.get("lr_scheduler_type", "cosine") != "cosine":
            raise ValueError("The default training recipe uses a cosine LR schedule.")
        warmup = min(int(self.max_steps * float(cfg.warmup_ratio)), self.max_steps - 1)

        def schedule(step):
            if step < warmup:
                return (step + 1) / max(warmup, 1)
            progress = min((step - warmup) / max(self.max_steps - warmup, 1), 1.0)
            return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2

        scheduler = LambdaLR(optimizer, schedule)
        plugin = self.accelerator.state.deepspeed_plugin
        if plugin is not None:
            # DeepSpeed clips inside engine.step(), before Accelerate.backward returns.
            plugin.deepspeed_config["gradient_clipping"] = float(cfg.max_grad_norm)
        self.model, self.optimizer, self.loader, self.scheduler = self.accelerator.prepare(
            model, optimizer, loader, scheduler
        )
        self.step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if cfg.resume:
            self.load_checkpoint(cfg.resume)

    def save_checkpoint(self):
        self.accelerator.wait_for_everyone()
        name = f"step_{self.step:06d}"
        if self.accelerator.is_main_process:
            weights = self.output_dir / "checkpoints" / "weights"
            weights.mkdir(parents=True, exist_ok=True)
            self.accelerator.unwrap_model(self.model).save_checkpoint(
                weights / f"{name}.pt", step=self.step
            )
        state = self.output_dir / "checkpoints" / "state" / name
        self.accelerator.save_state(str(state), safe_serialization=False)
        if self.accelerator.is_main_process:
            progress = dict(
                step=self.step,
                epoch=self.epoch,
                batch_in_epoch=self.batch_in_epoch,
                world_size=self.accelerator.num_processes,
                batch_size=int(self.cfg.batch_size),
                gradient_accumulation_steps=int(self.cfg.gradient_accumulation_steps),
                max_steps=self.max_steps,
                seed=int(self.cfg.seed),
                learning_rate=float(self.cfg.learning_rate),
                weight_decay=float(self.cfg.weight_decay),
                warmup_ratio=float(self.cfg.warmup_ratio),
                variant=getattr(self.accelerator.unwrap_model(self.model), "variant", None),
            )
            (state / "progress.json").write_text(json.dumps(progress, indent=2))
        self.accelerator.wait_for_everyone()

    def load_checkpoint(self, path):
        path = Path(path)
        if path.is_file():
            self.accelerator.unwrap_model(self.model).load_checkpoint(path)
            logger.info("Loaded model weights from %s; optimizer and step start fresh.", path)
            return
        progress = json.loads((path / "progress.json").read_text())
        expected = dict(
            world_size=self.accelerator.num_processes,
            batch_size=int(self.cfg.batch_size),
            gradient_accumulation_steps=int(self.cfg.gradient_accumulation_steps),
            max_steps=self.max_steps,
            seed=int(self.cfg.seed),
            learning_rate=float(self.cfg.learning_rate),
            weight_decay=float(self.cfg.weight_decay),
            warmup_ratio=float(self.cfg.warmup_ratio),
            variant=getattr(self.accelerator.unwrap_model(self.model), "variant", None),
        )
        progress.setdefault("variant", "full" if expected["variant"] is not None else None)
        for key, value in expected.items():
            if progress[key] != value:
                raise ValueError(
                    f"Full-state resume requires the original {key}={progress[key]}, got {value}."
                )
        self.accelerator.load_state(str(path))
        self.step, self.epoch, self.batch_in_epoch = (
            progress[k] for k in ("step", "epoch", "batch_in_epoch")
        )

    def train(self):
        self.accelerator.unwrap_model(self.model).configure_training()
        self.optimizer.zero_grad(set_to_none=True)
        last_saved_step = None
        while self.step < self.max_steps:
            self.loader.set_epoch(self.epoch)
            loader = (
                self.accelerator.skip_first_batches(self.loader, self.batch_in_epoch)
                if self.batch_in_epoch
                else self.loader
            )
            for sample in loader:
                self.batch_in_epoch += 1
                with self.accelerator.accumulate(self.model):
                    with self.accelerator.autocast():
                        loss, metrics = self.model(sample)
                    accumulation = int(self.cfg.gradient_accumulation_steps)
                    group_start = ((self.batch_in_epoch - 1) // accumulation) * accumulation
                    group_size = min(accumulation, len(self.loader) - group_start)
                    # Normalize a partial accumulation group by its actual microbatch count.
                    self.accelerator.backward(loss * (accumulation / group_size))
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(
                            self.model.parameters(), float(self.cfg.max_grad_norm)
                        )
                    self.optimizer.step()
                    if (
                        self.accelerator.sync_gradients
                        and not self.accelerator.optimizer_step_was_skipped
                    ):
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                if not self.accelerator.sync_gradients:
                    continue
                if self.accelerator.optimizer_step_was_skipped:
                    continue
                self.step += 1
                if int(self.cfg.log_every) > 0 and self.step % int(self.cfg.log_every) == 0:
                    payload = {
                        key: torch.as_tensor(value, device=loss.device).detach().float().reshape(())
                        for key, value in metrics.items()
                    }
                    payload["loss"] = loss.detach().float()
                    payload = {
                        k: self.accelerator.reduce(v, reduction="mean").item()
                        for k, v in payload.items()
                    }
                    if self.accelerator.is_main_process:
                        payload.update(
                            step=self.step, epoch=self.epoch, lr=self.scheduler.get_last_lr()[0]
                        )
                        with (self.output_dir / "metrics.jsonl").open("a") as f:
                            f.write(json.dumps(payload) + "\n")
                        logger.info(
                            "step=%d/%d loss=%.5f lr=%.3g",
                            self.step,
                            self.max_steps,
                            payload["loss"],
                            payload["lr"],
                        )
                if int(self.cfg.save_every) > 0 and self.step % int(self.cfg.save_every) == 0:
                    self.save_checkpoint()
                    last_saved_step = self.step
                if self.step >= self.max_steps:
                    break
            else:
                self.epoch += 1
                self.batch_in_epoch = 0
                continue
        if last_saved_step != self.step:
            self.save_checkpoint()
        self.accelerator.end_training()
