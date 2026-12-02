"""CPU checks of sampling, observation conditioning and the inference entry point."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import torch

from tacwam.models.tactile import SAFPretrainingModel
from tacwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from tacwam.runtime import run_inference
from test_training import ROOT, model


def observation():
    return {
        "input_image": torch.zeros(3, 32, 32),
        "z_ctrl_history": torch.randn(32, 128),
        "proprio": torch.randn(7),
        "context": torch.randn(4, 16),
        "context_mask": torch.tensor([True, True, False, False]),
    }


class InferenceTests(unittest.TestCase):
    def test_shifted_schedule_and_euler_endpoint(self):
        scheduler = WanContinuousFlowMatchScheduler()
        t, deltas = scheduler.build_inference_schedule(20, torch.device("cpu"), torch.float32)
        self.assertEqual(t[0], 1000)
        self.assertTrue((t[1:] < t[:-1]).all())
        self.assertTrue((deltas < 0).all())
        torch.testing.assert_close(deltas.sum(), torch.tensor(-1.0))
        sample = torch.tensor([[[3.0, 4.0]]])
        velocity = torch.tensor([[[1.0, 2.0]]])
        for delta in deltas:
            sample = scheduler.step(velocity, delta, sample)
        torch.testing.assert_close(sample, torch.tensor([[[2.0, 2.0]]]))
        t_uniform, delta_uniform = scheduler.build_inference_schedule(
            4, torch.device("cpu"), torch.float32, shift_override=1.0
        )
        torch.testing.assert_close(t_uniform, torch.tensor([1000.0, 750.0, 500.0, 250.0]))
        torch.testing.assert_close(delta_uniform, torch.full((4,), -0.25))

    def test_real_experts_seed_and_anchor_conditioning(self):
        m = model()
        sample = observation()
        history = sample["z_ctrl_history"].clone()
        predict = m._predict_inference_velocity
        seen = []

        def record(video, tactile, *args):
            self.assertEqual(video.shape, (1, 48, 1, 2, 2))
            torch.testing.assert_close(tactile[0, 0], history[-1], rtol=0, atol=0)
            seen.append(tactile.clone())
            return predict(video, tactile, *args)

        video_pre = m.video_expert.pre_dit

        def check_video(**kwargs):
            self.assertEqual(kwargs["timestep"].item(), 0)
            self.assertEqual(kwargs["context_mask"].tolist(), [[True, True, False, False, True]])
            return video_pre(**kwargs)

        rng = torch.random.get_rng_state().clone()
        with (
            patch.object(m, "_predict_inference_velocity", side_effect=record),
            patch.object(m.video_expert, "pre_dit", side_effect=check_video),
        ):
            first = m.infer(**sample, seed=42, num_inference_steps=3)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        second = m.infer(**sample, seed=42, num_inference_steps=3)
        self.assertEqual(len(seen), 3)
        self.assertEqual(first["action"].shape, (32, 7))
        self.assertEqual(first["tactile"].shape, (32, 128))
        torch.testing.assert_close(first["tactile"][0], history[-1], rtol=0, atol=0)
        torch.testing.assert_close(sample["z_ctrl_history"], history, rtol=0, atol=0)
        for name, value in first.items():
            torch.testing.assert_close(value, second[name], rtol=0, atol=0)
            self.assertEqual(value.device.type, "cpu")
            self.assertEqual(value.dtype, torch.float32)
            self.assertFalse(value.requires_grad)
            self.assertTrue(torch.isfinite(value).all())
        self.assertFalse(m.training)
        self.assertTrue(all(p.grad is None for p in m.parameters()))

    def test_sampling_integrates_velocity_and_reclamps_anchor(self):
        m = model()
        sample = observation()
        initial = {}

        def velocity(video, tactile, action, *args):
            if not initial:
                initial.update(action=action.clone(), tactile=tactile.clone())
            torch.testing.assert_close(tactile[0, 0], sample["z_ctrl_history"][-1])
            return torch.full_like(tactile, 2.0), torch.ones_like(action)

        with patch.object(m, "_predict_inference_velocity", side_effect=velocity):
            out = m.infer(**sample, seed=7, num_inference_steps=4)
        torch.testing.assert_close(out["action"], initial["action"][0] - 1)
        torch.testing.assert_close(out["tactile"][1:], initial["tactile"][0, 1:] - 2)
        torch.testing.assert_close(out["tactile"][0], sample["z_ctrl_history"][-1])

    def test_prompt_and_precomputed_context_agree(self):
        m = model()
        sample = observation()
        expected = m.infer(**sample, seed=5, num_inference_steps=2)
        context, mask = sample.pop("context"), sample.pop("context_mask")
        with patch.object(m, "encode_prompt", return_value=(context[None], mask[None])) as encode:
            actual = m.infer(**sample, prompt="Grasp.", seed=5, num_inference_steps=2)
            encode.assert_called_once_with("Grasp.")
        for name in expected:
            torch.testing.assert_close(expected[name], actual[name], rtol=0, atol=0)

    def test_invalid_observations_and_sampling_arguments(self):
        m = model()
        sample = observation()
        cases = [
            ({"input_image": torch.zeros(2, 3, 32, 32)}, "input_image"),
            ({"input_image": torch.zeros(3, 17, 32)}, "multiples of 16"),
            ({"z_ctrl_history": torch.empty(0, 128)}, "z_ctrl_history"),
            ({"proprio": None}, "proprio is required"),
            ({"context_mask": torch.ones(3)}, "context/context_mask"),
            ({"context_mask": torch.zeros(4)}, "at least one"),
            ({"prompt": "Grasp."}, "not both"),
            ({"action_horizon": 0}, "action_horizon"),
            ({"num_inference_steps": 0}, "num_inference_steps"),
            ({"sigma_shift": float("nan")}, "sigma_shift"),
        ]
        for overrides, message in cases:
            with self.subTest(overrides=list(overrides)):
                with self.assertRaisesRegex(ValueError, message):
                    m.infer(**(sample | overrides))

    def test_entrypoint_loads_joint_weights_and_writes_prediction(self):
        m = model()
        sample = observation()
        expected = m.infer(**sample, seed=42, num_inference_steps=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saf_path, checkpoint, input_path = root / "saf.pt", root / "joint.pt", root / "input.pt"
            SAFPretrainingModel(m.e_step, m.r_tac).save_checkpoint(saf_path)
            m.save_checkpoint(checkpoint)
            torch.save(sample, input_path)
            with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
                cfg = compose(
                    config_name="infer",
                    overrides=[
                        f"stage1_checkpoint={saf_path}",
                        f"checkpoint={checkpoint}",
                        f"input={input_path}",
                        f"output={root / 'result.pt'}",
                        "device=cpu",
                        "mixed_precision=no",
                        "num_inference_steps=2",
                        "model.load_text_encoder=false",
                    ],
                )
            self.assertTrue(cfg.model.skip_dit_load_from_pretrain)
            self.assertFalse(cfg.model.mot_checkpoint_mixed_attn)
            self.assertIsNone(cfg.model.action_dit_pretrained_path)
            restored = model()
            with patch("tacwam.runtime.instantiate", return_value=restored):
                actual = run_inference(cfg)
            saved = torch.load(cfg.output, weights_only=True)
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
                torch.testing.assert_close(saved[name], expected[name], rtol=0, atol=0)
            torch.save({"action": torch.zeros(32, 7)}, input_path)
            with patch("tacwam.runtime.instantiate") as build:
                with self.assertRaisesRegex(ValueError, "observation dictionary"):
                    run_inference(cfg)
                build.assert_not_called()
