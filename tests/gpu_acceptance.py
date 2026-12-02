"""Run full-size GPU training, resume and inference checks on synthetic observations."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch
from torch.utils.data import Dataset

from tacwam.datasets.synthetic import SyntheticTacWAMDataset
from tacwam.runtime import create_saf_model, load_inference_model, run_training
from tacwam.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]


class JointFixtureDataset(Dataset):
    def __init__(self, path, length=64):
        self.sample = torch.load(path, map_location="cpu", weights_only=True)
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return self.sample


def config(name, overrides=()):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name=name, overrides=list(overrides))


class MeasuredTrainer(Trainer):
    def save_checkpoint(self):
        # Save full state at update 1 for resume, then final weights for comparison/inference.
        if self.step == self.max_steps:
            self.accelerator.wait_for_everyone()
            if self.accelerator.is_main_process:
                directory = self.output_dir / "checkpoints/weights"
                directory.mkdir(parents=True, exist_ok=True)
                self.accelerator.unwrap_model(self.model).save_checkpoint(
                    directory / f"step_{self.step:06d}.pt", step=self.step
                )
            self.accelerator.wait_for_everyone()
            return
        super().save_checkpoint()

    def train(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        world_size = self.accelerator.num_processes
        rank = self.accelerator.process_index
        super().train()
        torch.cuda.synchronize()
        result = dict(
            updates=self.step,
            batch_size=self.cfg.batch_size,
            accumulation=self.cfg.gradient_accumulation_steps,
            world_size=world_size,
            precision=str(self.cfg.mixed_precision),
            optimizer_foreach=self.optimizer.param_groups[0].get("foreach"),
            optimizer_fused=self.optimizer.param_groups[0].get("fused"),
            optimizer_groups=len(self.optimizer.param_groups),
            train_seconds=time.perf_counter() - start,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        (self.output_dir / f"acceptance_rank{rank}.json").write_text(json.dumps(result, indent=2))


def train(args):
    overrides = [] if args.variant == "full" else [f"ablation={args.variant}"]
    cfg = config(f"train_{args.stage}", overrides)
    cfg.output_dir = str(args.root / args.run)
    cfg.max_steps = 2
    cfg.save_every = args.save_every
    cfg.log_every = 1
    cfg.num_workers = 0
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.resume:
        cfg.resume = str(args.root / args.resume)
    if args.stage == "saf":
        data = dict(_target_="tacwam.datasets.synthetic.SyntheticSAFDataset", length=64)
    else:
        cfg.stage1_checkpoint = str(args.root / "saf/checkpoints/weights/step_000002.pt")
        cfg.action_backbone = str(args.backbone)
        cfg.model.load_text_encoder = False
        if args.resume:
            cfg.model.skip_dit_load_from_pretrain = True
        data = dict(
            _target_="gpu_acceptance.JointFixtureDataset", path=str(args.root / "fixture.pt")
        )
    OmegaConf.update(cfg, "data", data, merge=False)
    with patch("tacwam.trainer.Trainer", MeasuredTrainer):
        run_training(cfg)


@torch.no_grad()
def prepare(args):
    from tacwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from tacwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    torch.manual_seed(42)
    device, dtype = "cuda", torch.bfloat16
    _, text_cfg, _, tokenizer_cfg = _resolve_configs(
        "Wan-AI/Wan2.2-TI2V-5B", "Wan-AI/Wan2.1-T2V-1.3B"
    )
    text_cfg.download_if_necessary()
    tokenizer_cfg.download_if_necessary()
    tokenizer = HuggingfaceTokenizer(name=tokenizer_cfg.path, seq_len=128, clean="whitespace")
    encoder = _load_registered_model(text_cfg.path, "wan_video_text_encoder", dtype, device)
    encoder.eval()
    ids, mask = tokenizer("Grasp the object.", return_mask=True, add_special_tokens=True)
    mask = mask.to(device=device, dtype=torch.bool)
    context = encoder(ids.to(device), mask).masked_fill(~mask.unsqueeze(-1), 0).cpu()[0]
    mask = mask.cpu()[0]
    del encoder
    torch.cuda.empty_cache()
    teacher = create_saf_model("Wan-AI/Wan2.2-TI2V-5B", model_dtype=dtype, device=device)
    teacher.load_checkpoint(args.root / "saf/checkpoints/weights/step_000002.pt")
    teacher.eval()
    force = torch.randn(32, 2, 35, 20, 3)
    flow = torch.randn_like(force)
    touch = torch.rand(32, 2, 3, 224, 128) * 2 - 1
    z = teacher.e_step(
        rectify=touch.to(device, dtype),
        force=force.to(device, dtype),
        mesh3dflow=flow.to(device, dtype),
    ).cpu()
    history = z.roll(-1, dims=0)
    video = torch.rand(1, 3, len(SyntheticTacWAMDataset.video_sample_indices), 224, 448) * 2 - 1
    latent = teacher.e_step.tactile_vae.encode(video.to(device, dtype), device=device).cpu()[0]
    sample = dict(
        input_latents=latent,
        context=context,
        context_mask=mask,
        action=torch.randn(32, 7),
        proprio=torch.randn(32, 7),
        tactile_history_z_ctrl=history,
        tactile_future_z_ctrl=z,
        tactile_target_force=force,
        tactile_target_mesh3dflow=flow,
        tactile_target_force_resultant=torch.randn(32, 12),
        tactile_history_contact=torch.randint(0, 2, (32,)).float(),
    )
    torch.save(sample, args.root / "fixture.pt")
    observation = dict(
        input_image=video[0, :, 0],
        z_ctrl_history=history,
        proprio=sample["proprio"][0],
        prompt="Grasp the object.",
    )
    torch.save(observation, args.root / "observation.pt")
    print("Prepared real UMT5, SAF and visual VAE features for synthetic observations.", flush=True)


def infer(args):
    overrides = [] if args.variant == "full" else [f"ablation={args.variant}"]
    cfg = config("infer", overrides)
    cfg.stage1_checkpoint = str(args.root / "saf/checkpoints/weights/step_000002.pt")
    cfg.checkpoint = str(args.root / args.run / "checkpoints/weights/step_000002.pt")
    model = load_inference_model(cfg)
    observation = torch.load(args.root / "observation.pt", map_location="cpu", weights_only=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    first = model.infer(**observation, seed=42)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    second = model.infer(**observation, seed=42)
    for key in first:
        assert torch.isfinite(first[key]).all(), key
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    torch.testing.assert_close(
        first["tactile"][0], observation["z_ctrl_history"][-1].float(), rtol=0, atol=0
    )
    report = dict(
        variant=args.variant,
        steps=20,
        seed=42,
        online_text=True,
        seconds=elapsed,
        repeatable=True,
        fixed_anchor=True,
        shapes={key: list(value.shape) for key, value in first.items()},
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    (args.root / args.run / "inference.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def compare(args):
    first = torch.load(
        args.root / args.run / "checkpoints/weights/step_000002.pt",
        map_location="cpu",
        weights_only=True,
    )
    second = torch.load(
        args.root / args.resume / "checkpoints/weights/step_000002.pt",
        map_location="cpu",
        weights_only=True,
    )
    largest, exact = 0.0, True
    for group in ("e_step", "r_tac", "mot", "tactile_history_encoder", "proprio_encoder"):
        for key, value in first.get(group, {}).items():
            other = second[group][key]
            difference = (value.float() - other.float()).abs().max().item()
            largest = max(largest, difference)
            exact = exact and torch.equal(value, other)
            torch.testing.assert_close(value, other, rtol=0.005, atol=0.005)
    report = dict(exact=exact, max_absolute_difference=largest, rtol=0.005, atol=0.005)
    (args.root / args.run / "resume_comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "prepare", "infer", "compare"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--stage", choices=("saf", "tacwam"), default="tacwam")
    parser.add_argument(
        "--variant",
        choices=("full", "no_history", "no_history_attn_at", "no_history_attn_vt"),
        default="full",
    )
    parser.add_argument("--run", default="full")
    parser.add_argument("--resume")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--backbone", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(4)
    globals()[args.phase](args)


if __name__ == "__main__":
    main()
