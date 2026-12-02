"""Run CPU training, checkpoint reload and inference with synthetic inputs."""

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from accelerate import Accelerator
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from tacwam.datasets.synthetic import SyntheticSAFDataset, SyntheticTacWAMDataset
from tacwam.models.tactile import (
    SAFEncoder,
    SAFPretrainingModel,
    TactileDecoder,
    TactileHistoryEncoder,
)
from tacwam.models.wan22.action_dit import ActionDiT
from tacwam.models.wan22.mot import MoT
from tacwam.models.wan22.tactile_dit import TactileDiT
from tacwam.models.wan22.tacwam import TacWAM
from tacwam.models.wan22.wan_video_dit import WanVideoDiT
from tacwam.trainer import Trainer
from tacwam.utils.pytorch_utils import set_global_seed


class PoolingVAE(nn.Module):
    """Encode example images with deterministic pooling and channel expansion."""

    temporal_downsample_factor = 4

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def encode(self, video, **kwargs):
        frames = (video.shape[2] - 1) // 4 + 1
        return F.adaptive_avg_pool3d(video, (frames, 2, 2)).repeat(1, 16, 1, 1, 1) * self.scale


def make_saf():
    return SAFPretrainingModel(SAFEncoder(PoolingVAE()), TactileDecoder())


def make_joint(teacher):
    shared = dict(
        hidden_dim=32,
        ffn_dim=64,
        text_dim=16,
        freq_dim=16,
        eps=1e-6,
        num_heads=2,
        attn_head_dim=8,
        num_layers=2,
    )
    video = WanVideoDiT(**shared, in_dim=48, out_dim=48, patch_size=(1, 2, 2))
    action = ActionDiT(**shared, action_dim=7)
    tactile = TactileDiT(**shared, tactile_dim=128, history_global_dim=16)
    return TacWAM(
        video,
        action,
        tactile,
        MoT({"video": video, "tactile": tactile, "action": action}, False),
        teacher.e_step.tactile_vae,
        teacher.e_step,
        teacher.r_tac,
        tactile_history_encoder=TactileHistoryEncoder(history_global_dim=16),
        text_dim=16,
        proprio_dim=7,
    )


def train_once(model, dataset, output):
    cfg = OmegaConf.create(
        dict(
            output_dir=str(output),
            batch_size=2,
            num_workers=0,
            learning_rate=1e-4,
            weight_decay=1e-2,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            num_epochs=1,
            max_steps=1,
            gradient_accumulation_steps=1,
            mixed_precision="no",
            max_grad_norm=1.0,
            seed=42,
            log_every=1,
            save_every=1,
            resume=None,
        )
    )
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    accelerator = Accelerator(
        cpu=True,
        mixed_precision="no",
        gradient_accumulation_steps=1,
        step_scheduler_with_optimizer=False,
    )
    trainer = Trainer(model, dataset, cfg, accelerator=accelerator)
    trainer.train()
    metrics = json.loads((output / "metrics.jsonl").read_text().splitlines()[-1])
    if trainer.step != 1 or not math.isfinite(metrics["loss"]):
        raise RuntimeError("The synthetic training update did not complete with a finite loss.")
    return output / "checkpoints/weights/step_000001.pt", metrics["loss"]


def run_smoke(output):
    set_global_seed(42)
    torch.set_num_threads(2)
    saf = make_saf()
    saf_weight = saf.r_tac.force_resultant_head[-1].weight.detach().clone()
    saf_path, saf_loss = train_once(
        saf, SyntheticSAFDataset(length=2, rectify_size=(32, 16)), output / "saf"
    )
    if torch.equal(saf_weight, saf.r_tac.force_resultant_head[-1].weight):
        raise RuntimeError("SAF parameters did not update.")
    teacher = make_saf()
    teacher.load_checkpoint(saf_path)
    joint = make_joint(teacher)
    action_weight = joint.action_expert.head.weight.detach().clone()
    joint_path, joint_loss = train_once(
        joint,
        SyntheticTacWAMDataset(length=2, video_size=(32, 32), text_dim=16, context_len=4),
        output / "tacwam",
    )
    if torch.equal(action_weight, joint.action_expert.head.weight):
        raise RuntimeError("TacWAM parameters did not update.")
    restored_teacher = make_saf()
    restored_teacher.load_checkpoint(saf_path)
    restored = make_joint(restored_teacher)
    restored.load_checkpoint(joint_path)
    for key, value in joint.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
    restored.eval()
    tactile = next(
        iter(DataLoader(SyntheticSAFDataset(length=32, rectify_size=(32, 16)), batch_size=32))
    )
    with torch.no_grad():
        history = restored.e_step(
            rectify=tactile["rectify"], force=tactile["force"], mesh3dflow=tactile["mesh3dflow"]
        )
    observation = dict(
        input_image=torch.zeros(3, 32, 32),
        z_ctrl_history=history,
        proprio=torch.zeros(7),
        context=torch.randn(4, 16),
        context_mask=torch.ones(4, dtype=torch.bool),
    )
    prediction = restored.infer(**observation, seed=42)
    repeated = restored.infer(**observation, seed=42)
    for name, shape in (("action", (32, 7)), ("tactile", (32, 128))):
        if prediction[name].shape != shape or not torch.isfinite(prediction[name]).all():
            raise RuntimeError(f"Invalid {name} prediction.")
        torch.testing.assert_close(prediction[name], repeated[name], rtol=0, atol=0)
    torch.testing.assert_close(prediction["tactile"][0], history[-1], rtol=0, atol=0)
    torch.save(observation, output / "observation.pt")
    torch.save(prediction, output / "prediction.pt")
    report = dict(
        status="passed",
        device="cpu",
        seed=42,
        pretrained_components=False,
        substitute_vae="deterministic pooling",
        saf_updates=1,
        joint_updates=1,
        saf_loss=saf_loss,
        joint_loss=joint_loss,
        inference_steps=20,
        output_shapes={k: list(v.shape) for k, v in prediction.items()},
        checkpoint_reload=True,
        fixed_anchor=True,
        repeatable=True,
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Empty directory in which to retain outputs."
    )
    args = parser.parse_args()
    if args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="tacwam-smoke-") as directory:
            report = run_smoke(Path(directory))
    else:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            parser.error("--output-dir must be empty; existing results will not be overwritten.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report = run_smoke(args.output_dir)
    print("SMOKE_TEST_PASS " + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
