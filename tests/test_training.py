"""CPU tests of model training and the batch interface."""

from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from accelerate import Accelerator, DataLoaderConfiguration
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from unittest.mock import patch
from tacwam.datasets.synthetic import SyntheticSAFDataset, SyntheticTacWAMDataset
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tacwam.models.tactile import (
    SAFEncoder,
    TactileDecoder,
    SAFPretrainingModel,
    TactileHistoryEncoder,
)
from tacwam.models.wan22.action_dit import ActionDiT
from tacwam.models.wan22.tactile_dit import TactileDiT
from tacwam.models.wan22.wan_video_dit import WanVideoDiT
from tacwam.models.wan22.mot import MoT
from tacwam.models.tactile.tactile_decoder import SpatialHead
from tacwam.models.wan22.tacwam import TacWAM
from tacwam.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class TinyVAE(nn.Module):
    temporal_downsample_factor = 4

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def encode(self, x, **kwargs):
        steps = (x.shape[2] - 1) // 4 + 1
        return F.adaptive_avg_pool3d(x.float(), (steps, 2, 2)).repeat(1, 16, 1, 1, 1) * self.scale


def model(variant="full"):
    shared = dict(
        hidden_dim=32,
        ffn_dim=64,
        text_dim=16,
        freq_dim=16,
        eps=1e-06,
        num_heads=2,
        attn_head_dim=8,
        num_layers=2,
    )
    video = WanVideoDiT(**shared, in_dim=48, out_dim=48, patch_size=(1, 2, 2))
    action = ActionDiT(**shared, action_dim=7)
    tactile = TactileDiT(**shared, tactile_dim=128, history_global_dim=16)
    vae = TinyVAE()
    return TacWAM(
        video_expert=video,
        action_expert=action,
        tactile_expert=tactile,
        mot=MoT({"video": video, "tactile": tactile, "action": action}, False),
        vae=vae,
        e_step=SAFEncoder(vae),
        r_tac=TactileDecoder(),
        tactile_history_encoder=TactileHistoryEncoder(history_global_dim=16),
        text_dim=16,
        proprio_dim=7,
        variant=variant,
    )


def batch():
    return dict(
        input_latents=torch.randn(2, 48, 3, 2, 2),
        context=torch.randn(2, 4, 16),
        context_mask=torch.ones(2, 4, dtype=torch.bool),
        action=torch.randn(2, 32, 7),
        proprio=torch.randn(2, 32, 7),
        tactile_history_z_ctrl=torch.randn(2, 32, 128),
        tactile_future_z_ctrl=torch.randn(2, 32, 128),
        tactile_target_force=torch.randn(2, 32, 2, 35, 20, 3),
        tactile_target_mesh3dflow=torch.randn(2, 32, 2, 35, 20, 3),
        tactile_target_force_resultant=torch.randn(2, 32, 12),
        tactile_history_contact=torch.randint(0, 2, (2, 32)).float(),
    )


def training_config(output, max_steps=2):
    return OmegaConf.create(
        dict(
            output_dir=str(output),
            batch_size=2,
            num_workers=0,
            learning_rate=0.0001,
            weight_decay=0.01,
            warmup_ratio=0.05,
            num_epochs=1,
            max_steps=max_steps,
            gradient_accumulation_steps=2,
            mixed_precision="no",
            max_grad_norm=1.0,
            seed=42,
            log_every=1,
            save_every=1,
            resume=None,
        )
    )


class Samples(torch.utils.data.Dataset):
    def __init__(self):
        self.samples = [{k: v[0] for k, v in batch().items()} for _ in range(12)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.accelerator = Accelerator(
            cpu=True, gradient_accumulation_steps=2, step_scheduler_with_optimizer=False
        )

    def test_joint_loss_gradients_and_checkpoint(self):
        m = model()
        m.configure_training()
        loss, metrics = m(batch())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for module in [
            m.video_expert,
            m.action_expert,
            m.tactile_expert,
            m.tactile_history_encoder,
        ]:
            self.assertTrue(
                any((p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
            )
        for module in [m.e_step, m.r_tac, m.vae]:
            self.assertTrue(
                all((p.grad is None and (not p.requires_grad) for p in module.parameters()))
            )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "joint.pt"
            m.save_checkpoint(p, step=7)
            other = model()
            other.load_checkpoint(p)
            self.assertTrue(
                all(
                    (
                        torch.equal(v, other.state_dict()[k])
                        for k, v in m.state_dict().items()
                        if not k.startswith(("vae.", "e_step.", "r_tac."))
                    )
                )
            )
        self.assertIn("loss_tac_targets", metrics)

    def test_semantic_loss_backpropagates_through_frozen_decoder(self):
        m = model()
        m.configure_training()
        m.loss_lambda_video = m.loss_lambda_action = m.loss_lambda_ctrl = m.loss_lambda_contact = 0
        loss, _ = m(batch())
        loss.backward()
        self.assertTrue(
            any(
                (
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in m.tactile_expert.parameters()
                )
            )
        )
        self.assertTrue(all((p.grad is None for p in m.r_tac.parameters())))

    def test_saf_loss_and_frozen_vae(self):
        vae = TinyVAE()
        m = SAFPretrainingModel(SAFEncoder(vae), TactileDecoder())
        m.configure_training()
        x = dict(
            rectify_latent=torch.randn(2, 2, 48, 2, 2),
            force=torch.randn(2, 2, 35, 20, 3),
            mesh3dflow=torch.randn(2, 2, 35, 20, 3),
            force_resultant=torch.randn(2, 12),
        )
        loss, _ = m(x)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNone(vae.scale.grad)
        self.assertFalse(vae.training)
        self.assertTrue(any((p.grad is not None for p in m.e_step.control_head.parameters())))

    def test_raw_teacher_forward(self):
        m = model()
        x = batch()
        x.pop("tactile_history_z_ctrl")
        x.pop("tactile_future_z_ctrl")
        for part in ("history", "future"):
            x[f"tactile_{part}_rectify"] = torch.randn(2, 2, 32, 3, 16, 16)
            x[f"tactile_{part}_force"] = torch.randn(2, 32, 2, 35, 20, 3)
            x[f"tactile_{part}_mesh3dflow"] = torch.randn(2, 32, 2, 35, 20, 3)
        loss, _ = m(x)
        self.assertTrue(torch.isfinite(loss))

    def test_agt_isolates_future_targets(self):
        m = model()
        mask = m._build_trimodal_attention_mask(6, 4, 3, 2, torch.device("cpu"))
        self.assertFalse(mask[:6, 6:].any())
        self.assertFalse(mask[6, 7:10].any())
        self.assertFalse(mask[6:10, 10:].any())
        self.assertFalse(mask[10:, 2:6].any())
        self.assertFalse(mask[10:, 7:10].any())
        self.assertTrue(mask[10:, 6].all())

    def test_training_accumulation_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = training_config(Path(tmp) / "uninterrupted", max_steps=4)
            data = Samples()
            m = model()
            initial = m.action_expert.head.weight.detach().clone()

            def accelerator():
                return Accelerator(
                    cpu=True,
                    gradient_accumulation_steps=2,
                    step_scheduler_with_optimizer=False,
                    dataloader_config=DataLoaderConfiguration(
                        use_seedable_sampler=True, data_seed=42
                    ),
                )

            trainer = Trainer(m, data, cfg, accelerator=accelerator())
            trainer.train()
            self.assertEqual(trainer.step, 4)
            self.assertFalse(torch.equal(initial, m.action_expert.head.weight))
            state = Path(cfg.output_dir) / "checkpoints/state/step_000002"
            cfg.resume = str(state)
            cfg.output_dir = str(Path(tmp) / "resumed")
            restored = model()
            resumed = Trainer(restored, data, cfg, accelerator=accelerator())
            self.assertEqual(resumed.step, 2)
            self.assertEqual(resumed.batch_in_epoch, 4)
            resumed.train()
            self.assertEqual(resumed.step, 4)
            self.assertEqual(resumed.epoch, trainer.epoch)
            self.assertEqual(resumed.batch_in_epoch, trainer.batch_in_epoch)
            for key, value in m.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)

    def test_checkpointed_mixed_attention(self):
        m = model()
        m.mot.mot_checkpoint_mixed_attn = True
        for expert in (m.video_expert, m.tactile_expert, m.action_expert):
            expert.use_gradient_checkpointing = True
        m.configure_training()
        loss, _ = m(batch())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(
            any(
                (
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in m.tactile_history_encoder.parameters()
                )
            )
        )

    def test_both_stage_configs(self):
        for stage, batch_size, accumulation in (("saf", 32, 1), ("tacwam", 8, 2)):
            with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
                cfg = compose(config_name=f"train_{stage}")
            self.assertTrue(OmegaConf.is_missing(cfg.data, "_target_"))
            self.assertEqual(cfg.stage_name, stage)
            self.assertEqual(cfg.batch_size, batch_size)
            self.assertEqual(cfg.gradient_accumulation_steps, accumulation)
            self.assertEqual(cfg.learning_rate, 0.0001)
            self.assertEqual(cfg.weight_decay, 0.01)
            self.assertEqual(cfg.num_epochs, 20)
            self.assertEqual(cfg.mixed_precision, "bf16")
            self.assertEqual(cfg.seed, 42)
            self.assertEqual(cfg.max_grad_norm, 1.0)
            self.assertEqual(cfg.lr_scheduler_type, "cosine")
            if stage == "saf":
                self.assertEqual(
                    dict(cfg.model.loss),
                    dict(lambda_force=1.0, lambda_resultant=1.5, lambda_flow=1.0),
                )
            else:
                self.assertEqual(
                    dict(cfg.model.loss),
                    dict(
                        lambda_video=1.0,
                        lambda_action=1.0,
                        lambda_ctrl=1.0,
                        lambda_tac_targets=0.5,
                        lambda_contact=0.1,
                    ),
                )
                self.assertEqual(cfg.model.proprio_dim, 7)
                for name in ("video_scheduler", "action_scheduler", "tactile_scheduler"):
                    self.assertEqual(cfg.model[name].train_shift, 5.0)
                    self.assertEqual(cfg.model[name].num_train_timesteps, 1000)

    def test_synthetic_datasets_feed_real_models(self):
        saf = SyntheticSAFDataset(length=2, rectify_size=(32, 16))
        sample = next(iter(DataLoader(saf, batch_size=2)))
        m = SAFPretrainingModel(SAFEncoder(TinyVAE()), TactileDecoder())
        loss, _ = m(sample)
        self.assertTrue(torch.isfinite(loss))
        joint = SyntheticTacWAMDataset(length=2, video_size=(32, 32), context_len=4, text_dim=16)
        sample = next(iter(DataLoader(joint, batch_size=2)))
        torch.testing.assert_close(
            sample["tactile_history_z_ctrl"][:, -1], sample["tactile_future_z_ctrl"][:, 0]
        )
        m = model()
        loss, _ = m(sample)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        state = torch.get_rng_state()
        torch.testing.assert_close(joint[0]["action"], joint[0]["action"])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_custom_dataloader_factory(self):
        cfg = OmegaConf.create(
            {
                "_target_": "torch.utils.data.DataLoader",
                "batch_size": 2,
                "dataset": {
                    "_target_": "tacwam.datasets.synthetic.SyntheticTacWAMDataset",
                    "length": 4,
                    "video_size": [32, 32],
                    "text_dim": 16,
                    "context_len": 4,
                },
            }
        )
        loader = instantiate(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            config = training_config(tmp, max_steps=1)
            trainer = Trainer(model(), loader, config, accelerator=self.accelerator)
            trainer.train()
            self.assertEqual(trainer.step, 1)
            self.assertTrue((Path(tmp) / "checkpoints/weights/step_000001.pt").exists())

    def test_training_entrypoints_with_external_data(self):
        from tacwam.runtime import run_training

        for stage in ("saf", "tacwam"):
            with tempfile.TemporaryDirectory() as tmp:
                with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
                    cfg = compose(config_name=f"train_{stage}")
                cfg.output_dir = tmp
                cfg.batch_size = 2
                cfg.num_workers = 0
                cfg.mixed_precision = "no"
                cfg.max_steps = 1
                cfg.log_every = 1
                if stage == "saf":
                    adapter = {
                        "_target_": "tacwam.datasets.synthetic.SyntheticSAFDataset",
                        "length": 4,
                        "rectify_size": [32, 16],
                    }
                    m = SAFPretrainingModel(SAFEncoder(TinyVAE()), TactileDecoder())
                else:
                    checkpoint = Path(tmp) / "teacher.pt"
                    checkpoint.touch()
                    cfg.stage1_checkpoint = str(checkpoint)
                    adapter = {
                        "_target_": "tacwam.datasets.synthetic.SyntheticTacWAMDataset",
                        "length": 4,
                        "video_size": [32, 32],
                        "text_dim": 16,
                        "context_len": 4,
                    }
                    m = model()
                OmegaConf.update(cfg, "data", adapter, merge=False, force_add=True)

                def factory(node, **kwargs):
                    if node._target_.startswith("tacwam.runtime.create_"):
                        return m.to(device=kwargs["device"], dtype=kwargs["model_dtype"])
                    return instantiate(node, **kwargs)

                with patch("tacwam.runtime.instantiate", side_effect=factory):
                    run_training(cfg)
                self.assertTrue((Path(tmp) / "checkpoints/weights/step_000001.pt").exists())
                self.assertFalse((Path(tmp) / "tactile_target_stats.json").exists())

    def test_spatial_decoder_preserves_side_component_and_pixel_axes(self):
        class Channels(nn.Module):
            def forward(self, x):
                return (
                    torch.arange(6 * 35 * 20)
                    .reshape(1, 6, 35, 20)
                    .expand(x.shape[0], -1, -1, -1)
                    .float()
                )

        head = SpatialHead(1)
        head.conv = Channels()
        field = head(torch.zeros(2, 1))
        for side in range(2):
            for component in range(3):
                expected = torch.arange(35 * 20).reshape(1, 35, 20).expand(2, -1, -1)
                expected = expected + (3 * side + component) * 35 * 20
                torch.testing.assert_close(
                    field[:, side, :, :, component], expected.float(), rtol=0, atol=0
                )
        self.assertEqual(head.state_dict()["layout_version"].item(), 2)

    def test_multilayer_agt_blocks_future_target_leakage(self):
        m = model()
        original = batch()
        changed = {k: v.clone() for k, v in original.items()}
        changed["input_latents"][:, :, 1:] += 100
        changed["tactile_future_z_ctrl"][:, 1:] -= 100
        observed = []
        forward = m.mot.forward

        def record(*args, **kwargs):
            result = forward(*args, **kwargs)
            observed.append({key: value.detach().clone() for key, value in result.items()})
            return result

        with patch.object(m.mot, "forward", side_effect=record):
            torch.manual_seed(9)
            m(original)
            torch.manual_seed(9)
            m(changed)
        torch.testing.assert_close(observed[0]["action"], observed[1]["action"], rtol=0, atol=0)
        torch.testing.assert_close(
            observed[0]["tactile"][:, :1], observed[1]["tactile"][:, :1], rtol=0, atol=0
        )
        self.assertFalse(torch.equal(observed[0]["tactile"][:, 1:], observed[1]["tactile"][:, 1:]))

    def test_contact_event_semantics(self):
        histories = torch.zeros(5, 32)
        histories[1] = 1
        histories[2, 16:] = 1
        histories[3, :16] = 1
        histories[4, 1::2] = 1
        expected = torch.tensor(
            [
                [0, 0, 0, 0, 0, 1],
                [1, 1, 0, 0, 1, 0],
                [1, 1, 1, 0, 1, 0],
                [0, 1, 0, 1, 0, 1],
                [1, 1, 1, 1, 0, 0],
            ]
        ).float()
        torch.testing.assert_close(TacWAM._build_contact_event_targets(histories), expected)

    def test_training_freeze_boundaries_and_cached_teacher_detach(self):
        m = model()
        m.train()
        self.assertFalse(m.e_step.training)
        self.assertFalse(m.r_tac.training)
        self.assertFalse(m.vae.training)
        self.assertTrue(m.mot.training)
        self.assertTrue(m.tactile_history_encoder.training)
        self.assertFalse(
            any(
                key.startswith(("dit.", "video_expert.", "action_expert.", "tactile_expert."))
                for key in m.state_dict()
            )
        )
        sample = batch()
        sample["tactile_history_z_ctrl"].requires_grad_()
        sample["tactile_future_z_ctrl"].requires_grad_()
        loss, metrics = m(sample)
        loss.backward()
        self.assertIsNone(sample["tactile_history_z_ctrl"].grad)
        self.assertIsNone(sample["tactile_future_z_ctrl"].grad)
        weighted = sum(
            metrics[name]
            for name in (
                "loss_video",
                "loss_action",
                "loss_ctrl",
                "loss_tac_targets",
                "loss_contact",
            )
        )
        torch.testing.assert_close(loss.detach(), weighted)

    def test_saf_reconstruction_loss_weights(self):
        m = SAFPretrainingModel(SAFEncoder(TinyVAE()), TactileDecoder())
        sample = dict(
            rectify_latent=torch.zeros(1, 2, 48, 2, 2),
            force=torch.full((1, 2, 35, 20, 3), 2.0),
            mesh3dflow=torch.full((1, 2, 35, 20, 3), 4.0),
            force_resultant=torch.full((1, 12), 3.0),
        )
        predictions = {
            key: torch.zeros_like(sample[key]) for key in ("force", "mesh3dflow", "force_resultant")
        }
        with patch.object(m.r_tac, "forward", return_value=predictions):
            loss, _ = m(sample)
        self.assertAlmostEqual(loss.item(), 1.5 + 1.5 * 2.5 + 3.5, places=6)

    def test_checkpoint_requires_format_and_complete_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            for make_model, required_key in (
                (model, "tactile_history_encoder"),
                (lambda: SAFPretrainingModel(SAFEncoder(TinyVAE()), TactileDecoder()), "r_tac"),
            ):
                m = make_model()
                m.save_checkpoint(path)
                payload = torch.load(path, weights_only=True)
                self.assertEqual(payload["format_version"], 2)
                restored = make_model()
                restored.load_checkpoint(path)
                del payload["format_version"]
                torch.save(payload, path)
                with self.assertRaisesRegex(ValueError, "format_version=2"):
                    restored.load_checkpoint(path)
                payload["format_version"] = 2
                del payload[required_key]
                torch.save(payload, path)
                with self.assertRaises(KeyError):
                    restored.load_checkpoint(path)

    def test_short_final_accumulation_group_is_not_underweighted(self):
        class ScalarModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(()))

            def configure_training(self):
                self.train()

            def forward(self, sample):
                return (self.weight - sample["target"]).square().mean(), {}

            def save_checkpoint(self, path, step=None):
                torch.save(self.state_dict(), path)

        m = ScalarModel()
        data = [{"target": torch.tensor(1.0)} for _ in range(3)]
        acc = Accelerator(
            cpu=True, gradient_accumulation_steps=2, step_scheduler_with_optimizer=False
        )
        captured = []
        clip = acc.clip_grad_norm_

        def record(parameters, max_norm):
            captured.append((m.weight.item(), m.weight.grad.item()))
            return clip(parameters, max_norm)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = training_config(tmp, max_steps=2)
            cfg.batch_size = 1
            cfg.max_grad_norm = 100.0
            with patch.object(acc, "clip_grad_norm_", side_effect=record):
                Trainer(m, data, cfg, accelerator=acc).train()
        self.assertEqual(len(captured), 2)
        for weight, grad in captured:
            self.assertAlmostEqual(grad, 2 * (weight - 1), places=5)

    def test_backbone_initialization_is_shared_by_action_and_tactile(self):
        common = dict(
            hidden_dim=32,
            ffn_dim=64,
            text_dim=16,
            freq_dim=16,
            eps=1e-6,
            num_heads=2,
            attn_head_dim=8,
            num_layers=2,
        )
        action = ActionDiT(**common, action_dim=7)
        backbone = {
            key: torch.full_like(value, 0.25)
            for key, value in action.state_dict().items()
            if key in ActionDiT.backbone_key_set(action.state_dict())
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "backbone.pt"
            torch.save(dict(meta=common, backbone_state_dict=backbone), path)
            loaded_action = ActionDiT.from_pretrained(
                dict(**common, action_dim=7), str(path), device="cpu", torch_dtype=torch.float32
            )
            loaded_touch = TactileDiT.from_pretrained(
                dict(**common, tactile_dim=128, history_global_dim=16),
                str(path),
                device="cpu",
                torch_dtype=torch.float32,
            )
        for name, value in backbone.items():
            torch.testing.assert_close(loaded_action.state_dict()[name], value)
            torch.testing.assert_close(loaded_touch.state_dict()[name], value)

    def test_online_prompt_encoding_preserves_padding_mask(self):
        class TextEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(4, 16)

            def forward(self, ids, mask):
                return self.embedding(ids)

        m = model()
        m.text_encoder = TextEncoder()
        expected_mask = torch.tensor([[True, True, False], [True, False, False]])
        m.tokenizer = lambda prompts, **kwargs: (
            torch.tensor([[1, 2, 0], [3, 0, 0]]),
            expected_mask.clone(),
        )
        m.configure_training()
        context, mask = m.encode_prompt(["one", "two"])
        self.assertTrue(torch.equal(mask, expected_mask))
        self.assertTrue(torch.equal(context[~mask], torch.zeros_like(context[~mask])))
        self.assertFalse(context.requires_grad)
        self.assertFalse(m.text_encoder.training)

    def test_visual_anchor_uses_clean_timestep(self):
        m = model()
        x = torch.randn(2, 48, 3, 2, 2)
        context = torch.randn(2, 4, 16)
        first = m.video_expert.pre_dit(x, torch.tensor([50.0, 900.0]), context)
        second = m.video_expert.pre_dit(x, torch.tensor([700.0, 100.0]), context)
        torch.testing.assert_close(first["t"][:, :1], second["t"][:, :1], rtol=0, atol=0)
        self.assertFalse(torch.equal(first["t"][:, 1:], second["t"][:, 1:]))

    def test_real_model_factories_with_stubbed_pretrained_components(self):
        from tacwam.runtime import create_saf_model, create_tacwam

        common = dict(
            hidden_dim=32,
            ffn_dim=64,
            text_dim=16,
            freq_dim=16,
            eps=1e-6,
            num_heads=2,
            attn_head_dim=8,
            num_layers=2,
        )
        video_cfg = dict(**common, in_dim=48, out_dim=48, patch_size=[1, 2, 2])
        tiny = model()
        vae_cfg = SimpleNamespace(path="dummy", download_if_necessary=lambda: None)
        components = SimpleNamespace(
            dit=tiny.video_expert,
            vae=TinyVAE(),
            text_encoder=None,
            tokenizer=None,
            dit_path="dummy",
            vae_path="dummy",
            text_encoder_path=None,
            tokenizer_path=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch(
                    "tacwam.models.wan22.helpers.loader._resolve_configs",
                    return_value=(None, None, vae_cfg, None),
                ),
                patch(
                    "tacwam.models.wan22.helpers.loader._load_registered_model",
                    side_effect=lambda *args, **kwargs: TinyVAE(),
                ),
            ):
                saf = create_saf_model(
                    "test",
                    device="cpu",
                    model_dtype=torch.float32,
                    loss=dict(lambda_force=1.0, lambda_resultant=1.5, lambda_flow=1.0),
                )
                path = Path(tmp) / "saf.pt"
                saf.save_checkpoint(path)
                with patch(
                    "tacwam.models.wan22.tacwam.load_wan22_ti2v_5b_components",
                    return_value=components,
                ):
                    joint = create_tacwam(
                        "test",
                        "test",
                        video_cfg,
                        dict(**common, action_dim=7),
                        dict(**common, tactile_dim=128, history_global_dim=16),
                        str(path),
                        skip_dit_load_from_pretrain=True,
                        load_text_encoder=False,
                        model_dtype=torch.float32,
                        device="cpu",
                    )
            loss, _ = joint(batch())
            self.assertTrue(torch.isfinite(loss))
            self.assertFalse(any(p.requires_grad for p in joint.r_tac.parameters()))

    def test_missing_adapter_fails_before_pretrained_loading(self):
        from tacwam.runtime import run_training

        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
            cfg = compose(config_name="train_saf")
        with patch("tacwam.runtime.instantiate") as build:
            with self.assertRaisesRegex(ValueError, "data._target_"):
                run_training(cfg)
            build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
