from __future__ import annotations
from typing import Any, Optional
import torch
import torch.nn.functional as F
from tacwam.models.tactile import SAFEncoder, TactileDecoder, TactileHistoryEncoder
from tacwam.utils.logging_config import get_logger
from .action_dit import ActionDiT
from .base import WorldActionModel
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .tactile_dit import TactileDiT

logger = get_logger(__name__)


class TacWAM(WorldActionModel):
    VARIANTS = ("full", "no_history", "no_history_attn_at", "no_history_attn_vt")

    @classmethod
    def validate_variant(cls, variant):
        if variant not in cls.VARIANTS:
            raise ValueError(f"variant must be one of {cls.VARIANTS}, got {variant!r}.")

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        tactile_expert: TactileDiT,
        mot: MoT,
        vae,
        e_step: SAFEncoder,
        r_tac: TactileDecoder,
        tactile_history_encoder: Optional[TactileHistoryEncoder] = None,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        tactile_train_shift: float = 5.0,
        tactile_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_ctrl: float = 1.0,
        loss_lambda_tac_targets: float = 0.5,
        loss_lambda_contact: float = 0.1,
        variant: str = "full",
    ):
        self.validate_variant(variant)
        if (
            e_step.z_ctrl_dim != tactile_expert.tactile_dim
            or r_tac.trunk[0].in_features != tactile_expert.tactile_dim
        ):
            raise ValueError(
                "SAF encoder, decoder and tactile expert must share the latent dimension."
            )
        self.variant = variant
        super().__init__(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_dim=text_dim,
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
        )
        self.e_step = e_step
        self.r_tac = r_tac
        self.tactile_history_encoder = None
        if self.use_tactile_history:
            self.tactile_history_encoder = (
                tactile_history_encoder
                if tactile_history_encoder is not None
                else TactileHistoryEncoder(
                    input_dim=int(tactile_expert.tactile_dim),
                    history_global_dim=int(tactile_expert.history_global_dim),
                )
            )
            if (
                self.tactile_history_encoder.input_dim != tactile_expert.tactile_dim
                or self.tactile_history_encoder.history_global_dim
                != tactile_expert.history_global_dim
            ):
                raise ValueError("History encoder dimensions must match the tactile expert.")
        self.train_tactile_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=tactile_num_train_timesteps, shift=tactile_train_shift
        )
        self.loss_lambda_ctrl = float(loss_lambda_ctrl)
        self.loss_lambda_tac_targets = float(loss_lambda_tac_targets)
        self.loss_lambda_contact = float(loss_lambda_contact) if self.use_tactile_history else 0.0
        if self.mot.mixtures["tactile"] is not tactile_expert:
            raise ValueError("Tactile expert must be registered in MoT.")
        self.to(device=self.device, dtype=self.torch_dtype)
        self.configure_training()

    @property
    def tactile_expert(self):
        return self.mot.mixtures["tactile"]

    @property
    def use_tactile_history(self):
        return self.variant == "full"

    def _empty_history_context(self, batch_size, reference):
        return reference.new_zeros(batch_size, self.tactile_expert.history_global_dim)

    def configure_training(self):
        self.requires_grad_(False)
        self.mot.requires_grad_(True)
        if self.tactile_history_encoder is not None:
            self.tactile_history_encoder.requires_grad_(True)
        if self.proprio_encoder is not None:
            self.proprio_encoder.requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        if self.text_encoder is not None:
            self.text_encoder.eval()
        self._freeze_stage1_teacher()
        return self

    def _freeze_stage1_teacher(self) -> None:
        self.e_step.eval()
        self.e_step.requires_grad_(False)
        self.r_tac.eval()
        self.r_tac.requires_grad_(False)

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 128,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        tactile_dit_config: dict[str, Any] | None = None,
        e_step: SAFEncoder | None = None,
        r_tac: TactileDecoder | None = None,
        action_dit_pretrained_path: str | None = None,
        tactile_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        tactile_train_shift: float = 5.0,
        tactile_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_ctrl: float = 1.0,
        loss_lambda_tac_targets: float = 0.5,
        loss_lambda_contact: float = 0.1,
        tactile_history_encoder_config: dict[str, Any] | None = None,
        variant: str = "full",
    ):
        cls.validate_variant(variant)
        if video_dit_config is None or tactile_dit_config is None:
            raise ValueError("`video_dit_config` and `tactile_dit_config` are required.")
        if e_step is None or r_tac is None:
            raise ValueError("Frozen stage1 teacher modules `e_step` and `r_tac` are required.")
        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )
        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        tactile_expert = TactileDiT.from_pretrained(
            tactile_dit_config=tactile_dit_config,
            tactile_dit_pretrained_path=tactile_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if tactile_history_encoder_config is None:
            tactile_history_encoder_config = {
                "input_dim": int(tactile_dit_config["tactile_dim"]),
                "history_global_dim": int(tactile_dit_config["history_global_dim"]),
            }
        tactile_history_encoder = None
        if variant == "full":
            tactile_history_encoder = TactileHistoryEncoder(**tactile_history_encoder_config).to(
                device=device, dtype=torch_dtype
            )
        for expert_name, expert in (("action", action_expert), ("tactile", tactile_expert)):
            if int(expert.num_heads) != int(video_expert.num_heads):
                raise ValueError(f"{expert_name} expert `num_heads` must match video expert.")
            if int(expert.attn_head_dim) != int(video_expert.attn_head_dim):
                raise ValueError(f"{expert_name} expert `attn_head_dim` must match video expert.")
            if int(len(expert.blocks)) != int(len(video_expert.blocks)):
                raise ValueError(f"{expert_name} expert `num_layers` must match video expert.")
        mot = MoT(
            mixtures={"video": video_expert, "tactile": tactile_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )
        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            tactile_expert=tactile_expert,
            mot=mot,
            vae=components.vae,
            e_step=e_step.to(device=device, dtype=torch_dtype),
            r_tac=r_tac.to(device=device, dtype=torch_dtype),
            tactile_history_encoder=tactile_history_encoder,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            tactile_train_shift=tactile_train_shift,
            tactile_num_train_timesteps=tactile_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            loss_lambda_ctrl=loss_lambda_ctrl,
            loss_lambda_tac_targets=loss_lambda_tac_targets,
            loss_lambda_contact=loss_lambda_contact,
            variant=variant,
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": "SKIPPED_PRETRAIN"
            if skip_dit_load_from_pretrain
            else action_dit_pretrained_path,
            "tactile_dit_backbone": "SKIPPED_PRETRAIN"
            if skip_dit_load_from_pretrain
            else tactile_dit_pretrained_path,
        }
        return model

    def _encode_teacher_tactile_sequence(
        self,
        tactile_rectify: torch.Tensor,
        tactile_force: torch.Tensor,
        tactile_mesh3dflow: torch.Tensor,
    ) -> torch.Tensor:
        tactile_rectify = tactile_rectify.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        tactile_force = tactile_force.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        tactile_mesh3dflow = tactile_mesh3dflow.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        if tactile_rectify.ndim != 6:
            raise ValueError(
                f"`tactile_rectify` must be [B, V, T, C, H, W], got {tuple(tactile_rectify.shape)}"
            )
        if tactile_force.ndim != 6 or tactile_mesh3dflow.ndim != 6:
            raise ValueError(
                f"`tactile_force`/`tactile_mesh3dflow` must be [B, T, V, 35, 20, 3], got {tuple(tactile_force.shape)} and {tuple(tactile_mesh3dflow.shape)}"
            )
        batch_size, num_views, num_steps, channels, height, width = tactile_rectify.shape
        if num_views != 2 or channels != 3 or num_steps < 1:
            raise ValueError(
                "Tactile images require two sensors, three RGB channels and at least one step."
            )
        field_shape = (batch_size, num_steps, 2, 35, 20, 3)
        if tactile_force.shape != field_shape or tactile_mesh3dflow.shape != field_shape:
            raise ValueError(f"Tactile force and mesh3dflow must both have shape {field_shape}.")
        rectify_steps = tactile_rectify.permute(0, 2, 1, 3, 4, 5).reshape(
            batch_size * num_steps, num_views, channels, height, width
        )
        force_steps = tactile_force.reshape(batch_size * num_steps, num_views, 35, 20, 3)
        flow_steps = tactile_mesh3dflow.reshape(batch_size * num_steps, num_views, 35, 20, 3)
        with torch.no_grad():
            z_ctrl = self.e_step(rectify=rectify_steps, force=force_steps, mesh3dflow=flow_steps)
        return z_ctrl.view(batch_size, num_steps, -1)

    def build_inputs(self, sample, tiled: bool = False):
        inputs = super().build_inputs(sample, tiled=tiled)
        required_keys = [
            "tactile_target_force",
            "tactile_target_mesh3dflow",
            "tactile_target_force_resultant",
        ]
        if self.use_tactile_history:
            required_keys.append("tactile_history_contact")
        missing = [key for key in required_keys if key not in sample]
        if missing:
            raise ValueError(
                f"TacWAM stage2 training requires tactile targets and, when history is enabled, history contact labels. Missing keys: {missing}"
            )
        has_cached_teacher = "tactile_future_z_ctrl" in sample and (
            not self.use_tactile_history or "tactile_history_z_ctrl" in sample
        )
        raw_keys = ["tactile_future_rectify", "tactile_future_force", "tactile_future_mesh3dflow"]
        if self.use_tactile_history:
            raw_keys += [
                "tactile_history_rectify",
                "tactile_history_force",
                "tactile_history_mesh3dflow",
            ]
        has_raw_teacher = all(key in sample for key in raw_keys)
        if not has_cached_teacher and (not has_raw_teacher):
            raise ValueError(
                "TacWAM stage2 training requires either cached `tactile_*_z_ctrl` or raw tactile history/future inputs."
            )
        batch_size = inputs["input_latents"].shape[0]
        tactile_future_len = inputs["action"].shape[1]
        for key, tail in (
            ("tactile_target_force", (2, 35, 20, 3)),
            ("tactile_target_mesh3dflow", (2, 35, 20, 3)),
            ("tactile_target_force_resultant", (12,)),
        ):
            expected = (batch_size, tactile_future_len, *tail)
            if sample[key].shape != expected:
                raise ValueError(f"{key} must have shape {expected}.")
        if tactile_future_len < 2:
            raise ValueError(
                "Tactile sequence must match the action horizon and include an anchor plus future targets."
            )
        inputs["tactile_history_z_ctrl"] = None
        inputs["tactile_future_z_ctrl"] = None
        inputs["tactile_history_rectify"] = None
        inputs["tactile_history_force"] = None
        inputs["tactile_history_mesh3dflow"] = None
        inputs["tactile_future_rectify"] = None
        inputs["tactile_future_force"] = None
        inputs["tactile_future_mesh3dflow"] = None
        if has_cached_teacher:
            if self.use_tactile_history:
                if sample["tactile_history_z_ctrl"].shape[0] != batch_size:
                    raise ValueError("Batch mismatch in cached tactile history z_ctrl.")
                inputs["tactile_history_z_ctrl"] = self._to_device_z_ctrl_sequence(
                    sample["tactile_history_z_ctrl"]
                )
            if sample["tactile_future_z_ctrl"].shape[0] != batch_size:
                raise ValueError("Batch mismatch in cached tactile future z_ctrl.")
            inputs["tactile_future_z_ctrl"] = self._to_device_z_ctrl_sequence(
                sample["tactile_future_z_ctrl"]
            )
            if inputs["tactile_future_z_ctrl"].shape[1] != tactile_future_len:
                raise ValueError(
                    "tactile_future_z_ctrl must match the action/tactile target horizon."
                )
        else:
            future_image = sample["tactile_future_rectify"]
            if future_image.ndim != 6 or future_image.shape[:3] != (
                batch_size,
                2,
                tactile_future_len,
            ):
                raise ValueError(
                    "tactile_future_rectify must be [B,2,T,3,H,W], matching the target horizon."
                )
            if self.use_tactile_history:
                history_image = sample["tactile_history_rectify"]
                if history_image.ndim != 6 or history_image.shape[:2] != (batch_size, 2):
                    raise ValueError(
                        "tactile_history_rectify must be [B,2,T,3,H,W], matching the batch."
                    )
                inputs["tactile_history_rectify"] = sample["tactile_history_rectify"]
                inputs["tactile_history_force"] = sample["tactile_history_force"]
                inputs["tactile_history_mesh3dflow"] = sample["tactile_history_mesh3dflow"]
            inputs["tactile_future_rectify"] = sample["tactile_future_rectify"]
            inputs["tactile_future_force"] = sample["tactile_future_force"]
            inputs["tactile_future_mesh3dflow"] = sample["tactile_future_mesh3dflow"]
        inputs["tactile_target_force"] = sample["tactile_target_force"].to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        inputs["tactile_target_mesh3dflow"] = sample["tactile_target_mesh3dflow"].to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        inputs["tactile_target_force_resultant"] = sample["tactile_target_force_resultant"].to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        if self.use_tactile_history:
            inputs["tactile_history_contact"] = sample["tactile_history_contact"].to(
                device=self.device, dtype=self.torch_dtype, non_blocking=True
            )
            history_len = (
                inputs["tactile_history_z_ctrl"].shape[1]
                if has_cached_teacher
                else inputs["tactile_history_rectify"].shape[2]
            )
            if inputs["tactile_history_contact"].shape != (batch_size, history_len):
                raise ValueError(
                    "tactile_history_contact must be [B,T], matching the history window."
                )
        tactile_is_pad = sample.get("tactile_is_pad", None)
        if tactile_is_pad is not None:
            if tactile_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['tactile_is_pad']` must be 2D [B, T], got shape {tuple(tactile_is_pad.shape)}"
                )
            if (
                tactile_is_pad.shape[0] != batch_size
                or tactile_is_pad.shape[1] != tactile_future_len
            ):
                raise ValueError(
                    f"`sample['tactile_is_pad']` shape mismatch: got {tuple(tactile_is_pad.shape)} vs expected {(batch_size, tactile_future_len)}"
                )
            inputs["tactile_is_pad"] = tactile_is_pad.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        else:
            inputs["tactile_is_pad"] = None
        return inputs

    @staticmethod
    def _recover_clean_sample_from_flow_match(
        noisy_sample: torch.Tensor,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        num_train_timesteps: int,
    ) -> torch.Tensor:
        sigma = (timestep / float(num_train_timesteps)).to(
            device=noisy_sample.device, dtype=noisy_sample.dtype
        )
        sigma = sigma.view(-1, *[1] * (noisy_sample.ndim - 1))
        return noisy_sample - sigma * model_output

    @staticmethod
    def _compute_tactile_target_loss_per_sample(
        pred_targets: dict[str, torch.Tensor],
        target_force: torch.Tensor,
        target_mesh3dflow: torch.Tensor,
        target_force_resultant: torch.Tensor,
        seq_is_pad: Optional[torch.Tensor],
    ) -> torch.Tensor:
        force_loss = F.mse_loss(
            pred_targets["force"].float(), target_force.float(), reduction="none"
        ).mean(dim=(2, 3, 4, 5))
        flow_loss = F.mse_loss(
            pred_targets["mesh3dflow"].float(), target_mesh3dflow.float(), reduction="none"
        ).mean(dim=(2, 3, 4, 5))
        resultant_loss = F.mse_loss(
            pred_targets["force_resultant"].float(),
            target_force_resultant.float(),
            reduction="none",
        ).mean(dim=2)
        loss_token = (force_loss + flow_loss + resultant_loss) / 3.0
        if seq_is_pad is None:
            return loss_token.mean(dim=1)
        valid = (~seq_is_pad).to(device=loss_token.device, dtype=loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (loss_token * valid).sum(dim=1) / valid_sum

    @staticmethod
    def _compute_sequence_loss_per_sample(
        pred_seq: torch.Tensor, target_seq: torch.Tensor, seq_is_pad: Optional[torch.Tensor]
    ) -> torch.Tensor:
        seq_loss_token = F.mse_loss(pred_seq.float(), target_seq.float(), reduction="none").mean(
            dim=2
        )
        if seq_is_pad is None:
            return seq_loss_token.mean(dim=1)
        valid = (~seq_is_pad).to(device=seq_loss_token.device, dtype=seq_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (seq_loss_token * valid).sum(dim=1) / valid_sum

    @staticmethod
    def _build_contact_event_targets(contact_history: torch.Tensor) -> torch.Tensor:
        if contact_history.ndim != 2:
            raise ValueError(
                f"`contact_history` must be [B, T], got {tuple(contact_history.shape)}"
            )
        contact = contact_history.float() > 0.5
        contact_now = contact[:, -1:].float()
        contact_ever = contact.any(dim=1, keepdim=True).float()
        if contact.shape[1] > 1:
            has_on = (~contact[:, :-1] & contact[:, 1:]).any(dim=1, keepdim=True).float()
            has_off = (contact[:, :-1] & ~contact[:, 1:]).any(dim=1, keepdim=True).float()
        else:
            has_on = torch.zeros_like(contact_now)
            has_off = torch.zeros_like(contact_now)
        recent_contact_duration = (
            contact.flip(dims=[1]).float().cumprod(dim=1).sum(dim=1, keepdim=True)
        )
        recent_no_contact_duration = (
            (~contact).flip(dims=[1]).float().cumprod(dim=1).sum(dim=1, keepdim=True)
        )
        stable_contact = ((contact_now > 0.5) & (recent_contact_duration >= 8)).float()
        stable_no_contact = ((contact_now <= 0.5) & (recent_no_contact_duration >= 8)).float()
        return torch.cat(
            [contact_now, contact_ever, has_on, has_off, stable_contact, stable_no_contact], dim=1
        )

    def _build_trimodal_attention_mask(
        self,
        video_seq_len: int,
        tactile_future_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_seq_len = video_seq_len + tactile_future_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)
        v_end = video_seq_len
        tf_end = v_end + tactile_future_len
        mask[:v_end, :v_end] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        if tactile_future_len > 0:
            first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
            if self.variant == "no_history_attn_vt":
                mask[:first_frame_tokens, v_end : v_end + 1] = True
                mask[first_frame_tokens:v_end, v_end:tf_end] = True
                mask[v_end : v_end + 1, :first_frame_tokens] = True
                mask[v_end + 1 : tf_end, :v_end] = True
            else:
                mask[v_end:tf_end, :first_frame_tokens] = True
            tactile_future_mask = torch.ones(
                (tactile_future_len, tactile_future_len), dtype=torch.bool, device=device
            )
            tactile_future_mask[0, 1:] = False
            mask[v_end:tf_end, v_end:tf_end] = tactile_future_mask
        mask[tf_end:, tf_end:] = True
        first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
        mask[tf_end:, :first_frame_tokens] = True
        if tactile_future_len > 0:
            tactile_end = (
                tf_end
                if self.variant in ("no_history_attn_at", "no_history_attn_vt")
                else v_end + 1
            )
            mask[tf_end:, v_end:tactile_end] = True
        return mask

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        if inputs["tactile_future_z_ctrl"] is not None:
            z_ctrl_future_teacher = inputs["tactile_future_z_ctrl"]
        else:
            z_ctrl_future_teacher = self._encode_teacher_tactile_sequence(
                tactile_rectify=inputs["tactile_future_rectify"],
                tactile_force=inputs["tactile_future_force"],
                tactile_mesh3dflow=inputs["tactile_future_mesh3dflow"],
            )
        if self.use_tactile_history:
            if inputs["tactile_history_z_ctrl"] is not None:
                z_ctrl_history = inputs["tactile_history_z_ctrl"]
            else:
                z_ctrl_history = self._encode_teacher_tactile_sequence(
                    tactile_rectify=inputs["tactile_history_rectify"],
                    tactile_force=inputs["tactile_history_force"],
                    tactile_mesh3dflow=inputs["tactile_history_mesh3dflow"],
                )
            history_out = self.tactile_history_encoder(z_ctrl_history)
            tactile_history_global = history_out.history_global
            contact_event_logits = history_out.aux_preds["contact_event"]
        else:
            tactile_history_global = self._empty_history_context(batch_size, z_ctrl_future_teacher)
            contact_event_logits = None
        tactile_is_pad = inputs["tactile_is_pad"]
        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=input_latents.dtype
        )
        latents_video = self.train_video_scheduler.add_noise(
            input_latents, noise_video, timestep_video
        )
        target_video = self.train_video_scheduler.training_target(
            input_latents, noise_video, timestep_video
        )
        latents_video[:, :, :1] = inputs["first_frame_latents"]
        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=action.dtype
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(
            action, noise_action, timestep_action
        )
        noise_tactile = torch.randn_like(z_ctrl_future_teacher)
        timestep_tactile = self.train_tactile_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=z_ctrl_future_teacher.dtype
        )
        noisy_tactile = self.train_tactile_scheduler.add_noise(
            z_ctrl_future_teacher, noise_tactile, timestep_tactile
        )
        noisy_tactile[:, 0:1] = z_ctrl_future_teacher[:, 0:1]
        target_tactile = self.train_tactile_scheduler.training_target(
            z_ctrl_future_teacher, noise_tactile, timestep_tactile
        )
        predictions = self._predict_velocity(
            latents_video,
            noisy_tactile,
            noisy_action,
            tactile_history_global,
            timestep_video,
            timestep_tactile,
            timestep_action,
            context,
            context_mask,
            decode_video=True,
        )
        pred_video = predictions["video"]
        pred_tactile = predictions["tactile"]
        pred_action = predictions["action"]
        pred_z_ctrl = self._recover_clean_sample_from_flow_match(
            noisy_sample=noisy_tactile,
            model_output=pred_tactile,
            timestep=timestep_tactile,
            num_train_timesteps=self.train_tactile_scheduler.num_train_timesteps,
        )
        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video[:, :, 1:], target_video[:, :, 1:], image_is_pad
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()
        action_loss_per_sample = self._compute_sequence_loss_per_sample(
            pred_seq=pred_action, target_seq=target_action, seq_is_pad=action_is_pad
        )
        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()
        tactile_loss_is_pad = tactile_is_pad[:, 1:] if tactile_is_pad is not None else None
        ctrl_loss_per_sample = self._compute_sequence_loss_per_sample(
            pred_tactile[:, 1:], target_tactile[:, 1:], tactile_loss_is_pad
        )
        tactile_weight = self.train_tactile_scheduler.training_weight(timestep_tactile).to(
            ctrl_loss_per_sample
        )
        loss_ctrl = (ctrl_loss_per_sample * tactile_weight).mean()
        pred_z_ctrl_for_loss = pred_z_ctrl[:, 1:]
        steps = pred_z_ctrl_for_loss.shape[1]
        pred_tactile_targets = self.r_tac(
            pred_z_ctrl_for_loss.reshape(-1, pred_z_ctrl_for_loss.shape[-1])
        )
        pred_tactile_targets = {
            key: value.reshape(batch_size, steps, *value.shape[1:])
            for key, value in pred_tactile_targets.items()
        }
        loss_tac_targets = self._compute_tactile_target_loss_per_sample(
            pred_tactile_targets,
            inputs["tactile_target_force"][:, 1:],
            inputs["tactile_target_mesh3dflow"][:, 1:],
            inputs["tactile_target_force_resultant"][:, 1:],
            tactile_loss_is_pad,
        ).mean()
        if self.use_tactile_history:
            contact_event_targets = self._build_contact_event_targets(
                inputs["tactile_history_contact"]
            )
            loss_contact = F.binary_cross_entropy_with_logits(
                contact_event_logits.float(), contact_event_targets.float()
            )
            contact_now_acc = (
                (
                    (contact_event_logits[:, 0].sigmoid() > 0.5)
                    == (contact_event_targets[:, 0] > 0.5)
                )
                .float()
                .mean()
            )
        else:
            loss_contact = loss_action.detach().new_zeros(())
        loss_total = (
            self.loss_lambda_video * loss_video
            + self.loss_lambda_action * loss_action
            + self.loss_lambda_ctrl * loss_ctrl
            + self.loss_lambda_tac_targets * loss_tac_targets
            + self.loss_lambda_contact * loss_contact
        )
        loss_dict = {
            "loss_total": loss_total.detach(),
            "loss_video": self.loss_lambda_video * loss_video.detach(),
            "loss_action": self.loss_lambda_action * loss_action.detach(),
            "loss_ctrl": self.loss_lambda_ctrl * loss_ctrl.detach(),
            "loss_tac_targets": self.loss_lambda_tac_targets * loss_tac_targets.detach(),
            "loss_contact": self.loss_lambda_contact * loss_contact.detach(),
        }
        if self.use_tactile_history:
            loss_dict["contact_now_acc"] = contact_now_acc.detach()
        return (loss_total, loss_dict)

    def _predict_velocity(
        self,
        video,
        tactile,
        action,
        history_global,
        t_video,
        t_tactile,
        t_action,
        context,
        context_mask,
        *,
        decode_video=False,
    ):
        pre = {
            "video": self.video_expert.pre_dit(
                x=video,
                timestep=t_video,
                context=context,
                context_mask=context_mask,
            ),
            "tactile": self.tactile_expert.pre_dit(
                tactile_future_tokens=tactile,
                tactile_history_global=history_global,
                timestep=t_tactile,
                context=context,
                context_mask=context_mask,
            ),
            "action": self.action_expert.pre_dit(
                action_tokens=action,
                timestep=t_action,
                context=context,
                context_mask=context_mask,
            ),
        }
        mask = self._build_trimodal_attention_mask(
            video_seq_len=pre["video"]["tokens"].shape[1],
            tactile_future_len=tactile.shape[1],
            action_seq_len=action.shape[1],
            video_tokens_per_frame=pre["video"]["meta"]["tokens_per_frame"],
            device=self.device,
        )
        tokens = self.mot(
            embeds_all={name: state["tokens"] for name, state in pre.items()},
            attention_mask=mask,
            freqs_all={name: state["freqs"] for name, state in pre.items()},
            context_all={
                name: {"context": state["context"], "mask": state["context_mask"]}
                for name, state in pre.items()
            },
            t_mod_all={name: state["t_mod"] for name, state in pre.items()},
        )
        streams = ("video", "tactile", "action") if decode_video else ("tactile", "action")
        return {name: self.mot.mixtures[name].post_dit(tokens[name], pre[name]) for name in streams}

    def _predict_inference_velocity(
        self, video, tactile, action, history_global, t_tactile, t_action, context, context_mask
    ):
        predictions = self._predict_velocity(
            video,
            tactile,
            action,
            history_global,
            torch.zeros(1, device=self.device, dtype=self.torch_dtype),
            t_tactile,
            t_action,
            context,
            context_mask,
        )
        return predictions["tactile"], predictions["action"]

    @torch.no_grad()
    def infer(
        self,
        input_image: torch.Tensor,
        z_ctrl_history: torch.Tensor,
        *,
        prompt: str | None = None,
        proprio: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        action_horizon: int = 32,
        num_inference_steps: int = 20,
        sigma_shift: float = 5.0,
        seed: int | None = None,
        tiled: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Sample one action/tactile chunk from current observations."""
        if not isinstance(action_horizon, int) or action_horizon < 1:
            raise ValueError("action_horizon must be a positive integer.")
        schedules = [
            scheduler.build_inference_schedule(
                num_inference_steps, self.device, self.torch_dtype, shift_override=sigma_shift
            )
            for scheduler in (self.train_action_scheduler, self.train_tactile_scheduler)
        ]
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[:2] != (1, 3):
            raise ValueError("input_image must be [3,H,W] or [1,3,H,W].")
        if any(size < 16 or size % 16 for size in input_image.shape[-2:]):
            raise ValueError("input_image height and width must be positive multiples of 16.")
        if z_ctrl_history.ndim == 2:
            z_ctrl_history = z_ctrl_history.unsqueeze(0)
        if (
            z_ctrl_history.ndim != 3
            or z_ctrl_history.shape[0] != 1
            or z_ctrl_history.shape[1] < 1
            or z_ctrl_history.shape[2] != self.tactile_expert.tactile_dim
        ):
            raise ValueError(
                "z_ctrl_history must be [T,D] or [1,T,D], with T >= 1 and SAF latent D."
            )
        if prompt is not None and (context is not None or context_mask is not None):
            raise ValueError("Provide prompt or context/context_mask, not both.")
        if prompt is None and (context is None or context_mask is None):
            raise ValueError("Provide prompt or both context and context_mask.")
        if self.proprio_encoder is not None and proprio is None:
            raise ValueError("proprio is required by this model's proprioception encoder.")
        if proprio is not None:
            if self.proprio_encoder is None:
                raise ValueError("This model has no proprioception encoder.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if proprio.shape != (1, self.proprio_dim):
                raise ValueError(f"proprio must be [{self.proprio_dim}] or [1,{self.proprio_dim}].")
        self.eval()
        if prompt is not None:
            if not isinstance(prompt, str):
                raise ValueError("prompt must be a single string.")
            context, context_mask = self.encode_prompt(prompt)
        if context.ndim == 2:
            context = context.unsqueeze(0)
        if context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)
        if (
            context.ndim != 3
            or context.shape[0] != 1
            or context.shape[1] < 1
            or context.shape[2] != self.text_dim
            or context_mask.shape != context.shape[:2]
        ):
            raise ValueError("context/context_mask must be [1,L,text_dim]/[1,L] (or unbatched).")
        context = context.to(device=self.device, dtype=self.torch_dtype)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool)
        if not context_mask.any():
            raise ValueError("context_mask must expose at least one text token.")
        context, context_mask = self._append_proprio_to_context(context, context_mask, proprio)
        history = z_ctrl_history.to(device=self.device, dtype=self.torch_dtype)
        history_global = (
            self.tactile_history_encoder(history).history_global
            if self.use_tactile_history
            else self._empty_history_context(1, history)
        )
        anchor = history[:, -1:]
        image = input_image.to(device=self.device, dtype=self.torch_dtype)
        video = self._encode_video_latents(image.unsqueeze(2), tiled=tiled)
        generator = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
        action = torch.randn(
            1, action_horizon, self.action_expert.action_dim, generator=generator
        ).to(device=self.device, dtype=self.torch_dtype)
        tactile = torch.randn(
            1, action_horizon, self.tactile_expert.tactile_dim, generator=generator
        ).to(device=self.device, dtype=self.torch_dtype)
        tactile[:, :1] = anchor
        (t_action, delta_action), (t_tactile, delta_tactile) = schedules
        for ta, da, tt, dt in zip(t_action, delta_action, t_tactile, delta_tactile):
            velocity_tactile, velocity_action = self._predict_inference_velocity(
                video, tactile, action, history_global, tt[None], ta[None], context, context_mask
            )
            tactile = self.train_tactile_scheduler.step(velocity_tactile, dt, tactile)
            tactile[:, :1] = anchor
            action = self.train_action_scheduler.step(velocity_action, da, action)
        return {
            "action": action[0].to(device="cpu", dtype=torch.float32),
            "tactile": tactile[0].to(device="cpu", dtype=torch.float32),
        }

    def save_checkpoint(self, path, step=None):
        payload = {
            "format_version": 2,
            "variant": self.variant,
            "mot": self.mot.state_dict(),
            "step": step,
        }
        if self.tactile_history_encoder is not None:
            payload["tactile_history_encoder"] = self.tactile_history_encoder.state_dict()
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 2:
            raise ValueError(
                f"Expected TacWAM checkpoint format_version=2, got {payload.get('format_version')!r}."
            )
        checkpoint_variant = payload.get("variant", "full")
        if checkpoint_variant != self.variant:
            raise ValueError(
                f"Checkpoint variant={checkpoint_variant!r} does not match model variant={self.variant!r}."
            )
        self.mot.load_state_dict(payload["mot"], strict=True)
        if self.tactile_history_encoder is not None:
            self.tactile_history_encoder.load_state_dict(
                payload["tactile_history_encoder"], strict=True
            )
        if self.proprio_encoder is not None:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        self._freeze_stage1_teacher()
        return payload

    def _to_device_z_ctrl_sequence(self, z_ctrl: torch.Tensor) -> torch.Tensor:
        if z_ctrl.ndim != 3:
            raise ValueError(f"`z_ctrl` must be [B, T, D], got {tuple(z_ctrl.shape)}")
        if z_ctrl.shape[-1] != int(self.e_step.z_ctrl_dim):
            raise ValueError(
                f"`z_ctrl` last dim must be {int(self.e_step.z_ctrl_dim)}, got {z_ctrl.shape[-1]}"
            )
        return z_ctrl.detach().to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
