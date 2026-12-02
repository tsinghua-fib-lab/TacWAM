"""Paper ablations share the model, optimizer and inference interfaces."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from accelerate import Accelerator
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch

from tacwam.models.tactile import SAFPretrainingModel
from tacwam.models.wan22.tacwam import TacWAM
from tacwam.models.wan22.wan_video_dit import WanVideoDiT
from tacwam.runtime import run_training
from test_inference import observation
from test_training import ROOT, TinyVAE, batch, model

ABLATIONS = TacWAM.VARIANTS[1:]


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Runtime entry-point tests share Accelerate's process-wide CPU state.
        cls.accelerator = Accelerator(cpu=True, mixed_precision="no")

    def test_configurations_only_change_variant_and_contact_weight(self):
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
            base = compose(config_name="train_tacwam")
            for variant in ABLATIONS:
                cfg = compose(config_name="train_tacwam", overrides=[f"ablation={variant}"])
                expected = OmegaConf.to_container(base.model, resolve=False)
                expected["variant"] = variant
                expected["loss"]["lambda_contact"] = 0.0
                self.assertEqual(OmegaConf.to_container(cfg.model, resolve=False), expected)
                for key in (
                    "batch_size",
                    "gradient_accumulation_steps",
                    "learning_rate",
                    "num_epochs",
                ):
                    self.assertEqual(cfg[key], base[key])
                inference = compose(config_name="infer", overrides=[f"ablation={variant}"])
                self.assertEqual(inference.model.variant, variant)
                self.assertEqual(inference.model.loss.lambda_contact, 0)
        self.assertEqual(
            {p.stem for p in (ROOT / "configs/ablation").glob("*.yaml")}, set(ABLATIONS)
        )

    def test_exact_visibility_for_every_query_key_block(self):
        # Query/key blocks: visual anchor, visual futures, tactile anchor,
        # tactile futures, actions. All entries within each block are identical.
        agt = [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 0, 1, 0, 0],
            [1, 0, 1, 1, 0],
            [1, 0, 1, 0, 1],
        ]
        at = [*agt[:4], [1, 0, 1, 1, 1]]
        vt = [
            [1, 0, 1, 0, 0],
            [1, 1, 1, 1, 0],
            [1, 0, 1, 0, 0],
            [1, 1, 1, 1, 0],
            [1, 0, 1, 1, 1],
        ]
        sizes = torch.tensor([2, 4, 1, 3, 3])
        for variant, blocks in zip(TacWAM.VARIANTS, (agt, agt, at, vt)):
            with self.subTest(variant=variant):
                expected = torch.tensor(blocks, dtype=torch.bool)
                expected = expected.repeat_interleave(sizes, dim=0).repeat_interleave(sizes, dim=1)
                actual = model(variant)._build_trimodal_attention_mask(
                    6, 4, 3, 2, torch.device("cpu")
                )
                self.assertTrue(torch.equal(actual, expected))

    def test_history_free_training_keeps_all_other_objectives(self):
        sample = {k: v for k, v in batch().items() if not k.startswith("tactile_history_")}
        for variant in ABLATIONS:
            with self.subTest(variant=variant):
                m = model(variant)
                self.assertIsNone(m.tactile_history_encoder)
                self.assertEqual(m.loss_lambda_contact, 0)
                self.assertFalse(
                    any(k.startswith("tactile_history_encoder.") for k in m.state_dict())
                )
                pre = m.tactile_expert.pre_dit

                def check_context(**kwargs):
                    self.assertEqual(kwargs["tactile_history_global"].count_nonzero().item(), 0)
                    return pre(**kwargs)

                with patch.object(m.tactile_expert, "pre_dit", side_effect=check_context):
                    loss, metrics = m(sample)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(metrics["loss_contact"].item(), 0)
                self.assertNotIn("contact_now_acc", metrics)
                for key in ("loss_video", "loss_action", "loss_ctrl", "loss_tac_targets"):
                    self.assertGreater(metrics[key].item(), 0)
                torch.testing.assert_close(
                    loss.detach(),
                    sum(
                        metrics[k]
                        for k in ("loss_video", "loss_action", "loss_ctrl", "loss_tac_targets")
                    ),
                )
                for expert in (m.video_expert, m.action_expert, m.tactile_expert):
                    self.assertTrue(
                        any(
                            p.grad is not None and p.grad.abs().sum() > 0
                            for p in expert.parameters()
                        )
                    )
                self.assertTrue(all(p.grad is None for p in m.r_tac.parameters()))
                torch.manual_seed(17)
                without_history, _ = m(sample)
                unused = dict(
                    sample,
                    tactile_history_z_ctrl=torch.full((2, 1, 128), float("nan")),
                    tactile_history_contact=torch.full((2, 1), float("nan")),
                )
                torch.manual_seed(17)
                with_unused_history, _ = m(unused)
                torch.testing.assert_close(without_history, with_unused_history, rtol=0, atol=0)

    def test_raw_future_inputs_do_not_require_raw_history(self):
        m = model("no_history")
        sample = {k: v for k, v in batch().items() if not k.startswith("tactile_history_")}
        del sample["tactile_future_z_ctrl"]
        sample.update(
            tactile_future_rectify=torch.randn(2, 2, 32, 3, 16, 16),
            tactile_future_force=torch.randn(2, 32, 2, 35, 20, 3),
            tactile_future_mesh3dflow=torch.randn(2, 32, 2, 35, 20, 3),
        )
        loss, _ = m(sample)
        self.assertTrue(torch.isfinite(loss))

    def test_inference_uses_current_anchor_without_past_history(self):
        sample = observation()
        current_only = dict(sample, z_ctrl_history=sample["z_ctrl_history"][-1:])
        for variant in ABLATIONS:
            with self.subTest(variant=variant):
                m = model(variant)
                full_window = m.infer(**sample, seed=7, num_inference_steps=2)
                current = m.infer(**current_only, seed=7, num_inference_steps=2)
                for name in current:
                    torch.testing.assert_close(current[name], full_window[name], rtol=0, atol=0)
                torch.testing.assert_close(current["tactile"][0], sample["z_ctrl_history"][-1])

    def test_weight_roundtrip_and_variant_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            for variant in TacWAM.VARIANTS:
                m = model(variant)
                m.save_checkpoint(path)
                payload = torch.load(path, weights_only=True)
                self.assertEqual(payload["variant"], variant)
                self.assertEqual("tactile_history_encoder" in payload, variant == "full")
                restored = model(variant)
                restored.load_checkpoint(path)
                for name, value in m.mot.state_dict().items():
                    torch.testing.assert_close(
                        value, restored.mot.state_dict()[name], rtol=0, atol=0
                    )
                other = (
                    "no_history_attn_at"
                    if variant != "no_history_attn_at"
                    else "no_history_attn_vt"
                )
                with self.assertRaisesRegex(ValueError, "Checkpoint variant"):
                    model(other).load_checkpoint(path)

    def test_shared_training_entrypoint_for_three_ablations_and_resume_guard(self):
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
        video_cfg = dict(common, in_dim=48, out_dim=48, patch_size=[1, 2, 2])
        vae_cfg = SimpleNamespace(path="stub", download_if_necessary=lambda: None)

        def components(**kwargs):
            return SimpleNamespace(
                dit=WanVideoDiT(**kwargs["dit_config"]),
                vae=TinyVAE(),
                text_encoder=None,
                tokenizer=None,
                dit_path="stub",
                vae_path="stub",
                text_encoder_path=None,
                tokenizer_path=None,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher = model()
            saf = root / "saf.pt"
            SAFPretrainingModel(teacher.e_step, teacher.r_tac).save_checkpoint(saf)
            with (
                patch(
                    "tacwam.models.wan22.helpers.loader._resolve_configs",
                    return_value=(None, None, vae_cfg, None),
                ),
                patch(
                    "tacwam.models.wan22.helpers.loader._load_registered_model",
                    side_effect=lambda *args, **kwargs: TinyVAE(),
                ),
                patch(
                    "tacwam.models.wan22.tacwam.load_wan22_ti2v_5b_components",
                    side_effect=components,
                ),
                patch(
                    "tacwam.models.wan22.tacwam.TactileHistoryEncoder",
                    side_effect=AssertionError("History encoder must not be constructed"),
                ),
            ):
                for variant in ABLATIONS:
                    with initialize_config_dir(
                        config_dir=str(ROOT / "configs"), version_base="1.3"
                    ):
                        cfg = compose(config_name="train_tacwam", overrides=[f"ablation={variant}"])
                    cfg.stage1_checkpoint = str(saf)
                    cfg.output_dir = str(root / variant)
                    cfg.batch_size = 2
                    cfg.gradient_accumulation_steps = 1
                    cfg.num_workers = 0
                    cfg.max_steps = 1
                    cfg.mixed_precision = "no"
                    cfg.model.skip_dit_load_from_pretrain = True
                    cfg.model.load_text_encoder = False
                    cfg.model.mot_checkpoint_mixed_attn = False
                    for key, value in (
                        ("model.video_dit_config", video_cfg),
                        ("model.action_dit_config", dict(common, action_dim=7)),
                        (
                            "model.tactile_dit_config",
                            dict(common, tactile_dim=128, history_global_dim=16),
                        ),
                        (
                            "data",
                            dict(
                                _target_="tacwam.datasets.synthetic.SyntheticTacWAMDataset",
                                length=2,
                                video_size=[32, 32],
                                text_dim=16,
                                context_len=4,
                            ),
                        ),
                    ):
                        OmegaConf.update(cfg, key, value, merge=False)
                    run_training(cfg)
                    weights = root / variant / "checkpoints/weights/step_000001.pt"
                    payload = torch.load(weights, weights_only=True)
                    self.assertEqual(payload["variant"], variant)
                    self.assertNotIn("tactile_history_encoder", payload)
                cfg.resume = str(root / "no_history_attn_at/checkpoints/state/step_000001")
                cfg.output_dir = str(root / "mismatch")
                with self.assertRaisesRegex(ValueError, "variant"):
                    run_training(cfg)

    def test_unlisted_variant_fails_before_loading_models(self):
        from tacwam.runtime import create_tacwam

        with patch("tacwam.runtime.create_saf_model") as load:
            with self.assertRaisesRegex(ValueError, "variant must be"):
                create_tacwam("stub", "stub", {}, {}, {}, "saf.pt", variant="other")
            load.assert_not_called()
