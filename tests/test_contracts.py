"""Public input, configuration and portable checkpoint boundaries."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import torch
from torch.utils.data import DataLoader

from tacwam.datasets.synthetic import SyntheticTacWAMDataset
from tacwam.models.tactile import SAFPretrainingModel
from tacwam.models.wan22.action_dit import ActionDiT
from tacwam.models.wan22.tactile_dit import TactileDiT
from tacwam.models.wan22.helpers.io import ModelConfig
from tacwam.models.wan22.wan_video_text_encoder import basic_clean
from test_training import ROOT, batch, model


class ContractTests(unittest.TestCase):
    def test_video_subsampling_and_cached_latents_share_temporal_alignment(self):
        dataset = SyntheticTacWAMDataset(length=2, video_size=(32, 32), context_len=4, text_dim=16)
        self.assertEqual(dataset.video_sample_indices, (0, 4, 8, 12, 16, 20, 24, 28, 32))
        sample = next(iter(DataLoader(dataset, batch_size=2)))
        self.assertEqual(sample["video"].shape, (2, 3, 9, 32, 32))
        self.assertEqual(sample["action"].shape, (2, 32, 7))

        m = model()
        raw_inputs = m.build_inputs(sample)
        self.assertEqual(raw_inputs["input_latents"].shape[2], 3)
        cached_sample = dict(sample)
        cached_sample.pop("video")
        cached_sample["input_latents"] = raw_inputs["input_latents"]
        cached_inputs = m.build_inputs(cached_sample)
        torch.testing.assert_close(raw_inputs["input_latents"], cached_inputs["input_latents"])
        torch.testing.assert_close(raw_inputs["action"], cached_inputs["action"])

    def test_architecture_and_inference_defaults(self):
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
            cfg = compose(config_name="train_tacwam")
            inference = compose(config_name="infer")
        self.assertEqual(cfg.model.tokenizer_max_len, 128)
        self.assertEqual(cfg.model.stage1_e_step_config.z_ctrl_dim, 128)
        self.assertEqual(cfg.model.stage1_r_tac_config.hidden_dim, 256)
        for stream, width in (("video", 3072), ("action", 1024), ("tactile", 1024)):
            expert = cfg.model[f"{stream}_dit_config"]
            self.assertEqual(expert.hidden_dim, width)
            self.assertEqual(expert.num_layers, 30)
            self.assertEqual(expert.num_heads, 24)
            self.assertEqual(expert.attn_head_dim, 128)
        history = cfg.model.tactile_history_encoder_config
        self.assertEqual(
            (history.input_dim, history.hidden_dim, history.history_global_dim), (128, 256, 256)
        )
        self.assertEqual(
            (history.num_layers, history.conv_kernel_size, history.contact_event_dim), (3, 3, 6)
        )
        self.assertEqual(
            (
                inference.action_horizon,
                inference.num_inference_steps,
                inference.sigma_shift,
                inference.seed,
            ),
            (32, 20, 5.0, 42),
        )

    def test_malformed_batches_cannot_broadcast_across_samples(self):
        m = model()
        sample = batch()
        cases = (
            ({"action": sample["action"][:1]}, "action must match"),
            ({"proprio": sample["proprio"][:1]}, "proprio must be"),
            ({"context_mask": sample["context_mask"][:1]}, "context/context_mask"),
            ({"tactile_future_z_ctrl": sample["tactile_future_z_ctrl"][:, :1]}, "target horizon"),
            (
                {"tactile_target_force_resultant": sample["tactile_target_force_resultant"][:1]},
                "tactile_target_force_resultant",
            ),
            (
                {"tactile_history_contact": sample["tactile_history_contact"][:, :1]},
                "history window",
            ),
        )
        for overrides, message in cases:
            with self.subTest(field=list(overrides)[0]):
                with self.assertRaisesRegex(ValueError, message):
                    m.build_inputs(sample | overrides)
        with self.assertRaisesRegex(ValueError, "mesh3dflow must both"):
            m._encode_teacher_tactile_sequence(
                torch.zeros(2, 2, 3, 3, 16, 16),
                torch.zeros(2, 3, 2, 35, 20, 3),
                torch.zeros(2, 2, 3, 35, 20, 3),
            )
        saf = SAFPretrainingModel(m.e_step, m.r_tac)
        with self.assertRaisesRegex(ValueError, "force_resultant must be"):
            saf(
                {
                    "force": torch.zeros(2, 2, 35, 20, 3),
                    "mesh3dflow": torch.zeros(2, 2, 35, 20, 3),
                    "force_resultant": torch.zeros(2, 1, 12),
                    "rectify_latent": torch.zeros(2, 2, 48, 2, 2),
                }
            )

    def test_relative_backbone_paths_use_the_callers_working_directory(self):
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
        source = ActionDiT(**common, action_dim=7)
        backbone = {
            k: v
            for k, v in source.state_dict().items()
            if k in ActionDiT.backbone_key_set(source.state_dict())
        }
        with tempfile.TemporaryDirectory() as tmp:
            torch.save(dict(meta=common, backbone_state_dict=backbone), Path(tmp) / "backbone.pt")
            with patch("os.getcwd", return_value=tmp):
                action = ActionDiT.from_pretrained(
                    dict(common, action_dim=7),
                    "backbone.pt",
                    device="cpu",
                    torch_dtype=torch.float32,
                )
                tactile = TactileDiT.from_pretrained(
                    dict(common, tactile_dim=128, history_global_dim=16),
                    "backbone.pt",
                    device="cpu",
                    torch_dtype=torch.float32,
                )
        for name, value in backbone.items():
            torch.testing.assert_close(action.state_dict()[name], value, rtol=0, atol=0)
            torch.testing.assert_close(tactile.state_dict()[name], value, rtol=0, atol=0)

    def test_missing_offline_weights_fail_with_cache_instructions(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(
                "os.environ", {"TACWAM_MODEL_BASE_PATH": tmp, "TACWAM_SKIP_DOWNLOAD": "true"}
            ):
                cfg = ModelConfig(model_id="example/model", origin_file_pattern="*.safetensors")
                with patch.object(cfg, "download") as download:
                    with self.assertRaisesRegex(FileNotFoundError, "TACWAM_MODEL_BASE_PATH"):
                        cfg.download_if_necessary()
                    download.assert_not_called()

    def test_text_cleaning_repairs_encoding_and_html(self):
        self.assertEqual(basic_clean("FranÃ§ais &amp; touch"), "Français & touch")
