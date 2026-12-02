"""Model factories and the training/inference launch paths."""

from pathlib import Path
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed

logger = get_logger(__name__)


def _mixed_precision_to_model_dtype(precision):
    dtypes = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    if precision not in dtypes:
        raise ValueError("mixed_precision must be no, fp16, or bf16.")
    return dtypes[precision]


def _config_dict(value, name):
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping.")
    return dict(value)


def create_saf_model(
    model_id,
    redirect_common_files=True,
    e_step=None,
    r_tac=None,
    loss=None,
    model_dtype=torch.bfloat16,
    device="cuda",
):
    from .models.tactile import SAFEncoder, TactileDecoder, SAFPretrainingModel
    from .models.wan22.helpers.loader import _resolve_configs, _load_registered_model

    _, _, vae_cfg, _ = _resolve_configs(model_id, "Wan-AI/Wan2.1-T2V-1.3B", redirect_common_files)
    vae_cfg.download_if_necessary()
    vae = _load_registered_model(
        vae_cfg.path, "wan_video_vae", torch_dtype=model_dtype, device=device
    )
    encoder = SAFEncoder(vae, **_config_dict(e_step, "e_step"))
    decoder = TactileDecoder(**_config_dict(r_tac, "r_tac"))
    if encoder.z_ctrl_dim != decoder.trunk[0].in_features:
        raise ValueError("SAF encoder and decoder latent dimensions must match.")
    return SAFPretrainingModel(
        encoder, decoder, device=device, torch_dtype=model_dtype, **_config_dict(loss, "loss")
    )


def create_tacwam(
    model_id,
    tokenizer_model_id,
    video_dit_config,
    action_dit_config,
    tactile_dit_config,
    stage1_teacher_checkpoint_path,
    stage1_e_step_config=None,
    stage1_r_tac_config=None,
    tactile_history_encoder_config=None,
    tokenizer_max_len=128,
    load_text_encoder=True,
    proprio_dim=7,
    redirect_common_files=True,
    action_dit_pretrained_path=None,
    tactile_dit_pretrained_path=None,
    skip_dit_load_from_pretrain=False,
    mot_checkpoint_mixed_attn=True,
    video_scheduler=None,
    action_scheduler=None,
    tactile_scheduler=None,
    loss=None,
    model_dtype=torch.bfloat16,
    device="cuda",
    variant="full",
):
    from .models.wan22.tacwam import TacWAM

    TacWAM.validate_variant(variant)
    if not stage1_teacher_checkpoint_path:
        raise ValueError("stage1_teacher_checkpoint_path is required for joint training.")
    teacher = create_saf_model(
        model_id,
        redirect_common_files,
        e_step=stage1_e_step_config,
        r_tac=stage1_r_tac_config,
        model_dtype=model_dtype,
        device=device,
    )
    teacher.load_checkpoint(stage1_teacher_checkpoint_path)
    schedule_args = {}
    for stream, cfg in (
        ("video", video_scheduler),
        ("action", action_scheduler),
        ("tactile", tactile_scheduler),
    ):
        cfg = _config_dict(cfg, stream + "_scheduler")
        schedule_args[stream + "_train_shift"] = float(cfg.get("train_shift", 5.0))
        schedule_args[stream + "_num_train_timesteps"] = int(cfg.get("num_train_timesteps", 1000))
    weights = dict(
        lambda_video=1.0,
        lambda_action=1.0,
        lambda_ctrl=1.0,
        lambda_tac_targets=0.5,
        lambda_contact=0.1,
    )
    given = _config_dict(loss, "loss")
    if set(given) - set(weights):
        raise ValueError(f"Unknown joint loss weights: {set(given) - set(weights)}")
    weights.update(given)
    model = TacWAM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=tokenizer_max_len,
        load_text_encoder=load_text_encoder,
        proprio_dim=proprio_dim,
        redirect_common_files=redirect_common_files,
        video_dit_config=_config_dict(video_dit_config, "video_dit_config"),
        action_dit_config=_config_dict(action_dit_config, "action_dit_config"),
        tactile_dit_config=_config_dict(tactile_dit_config, "tactile_dit_config"),
        tactile_history_encoder_config=_config_dict(tactile_history_encoder_config, "history")
        or None,
        e_step=teacher.e_step,
        r_tac=teacher.r_tac,
        action_dit_pretrained_path=action_dit_pretrained_path,
        tactile_dit_pretrained_path=tactile_dit_pretrained_path,
        skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        variant=variant,
        **schedule_args,
        **{"loss_" + key: float(value) for key, value in weights.items()},
    )
    model.model_paths["stage1_teacher_checkpoint"] = str(stage1_teacher_checkpoint_path)
    return model


def run_training(cfg):
    """Build a caller-supplied Dataset/DataLoader and run one training stage."""
    from accelerate import Accelerator, DataLoaderConfiguration
    from .trainer import Trainer

    if OmegaConf.is_missing(cfg.data, "_target_"):
        raise ValueError(
            "Set data._target_ to your Dataset class or DataLoader factory. See the batch contract and synthetic examples in README.md."
        )
    if cfg.stage_name == "tacwam":
        checkpoint = cfg.get("stage1_checkpoint")
        if not checkpoint or not Path(checkpoint).is_file():
            raise ValueError("Stage 2 requires stage1_checkpoint from SAF pretraining.")
    accelerator = Accelerator(
        gradient_accumulation_steps=int(cfg.gradient_accumulation_steps),
        mixed_precision=str(cfg.mixed_precision),
        step_scheduler_with_optimizer=False,
        dataloader_config=DataLoaderConfiguration(
            use_seedable_sampler=True, data_seed=int(cfg.seed)
        ),
    )
    setup_logging(is_main_process=accelerator.is_main_process)
    set_global_seed(int(cfg.seed))
    data = instantiate(cfg.data)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)
    dtype = _mixed_precision_to_model_dtype(cfg.mixed_precision)
    model = instantiate(cfg.model, model_dtype=dtype, device=str(accelerator.device))
    Trainer(model, data, cfg, accelerator=accelerator).train()


def load_inference_model(cfg):
    """Load SAF and joint weights using the architecture in cfg.model."""
    for name in ("stage1_checkpoint", "checkpoint"):
        if not Path(cfg[name]).is_file():
            raise ValueError(f"{name} must point to a model weight file.")
    model = instantiate(
        cfg.model,
        model_dtype=_mixed_precision_to_model_dtype(cfg.mixed_precision),
        device=str(cfg.device),
    )
    model.load_checkpoint(cfg.checkpoint)
    model.eval()
    logger.info("SAF and TacWAM checkpoints loaded. Inference model ready.")
    return model


def run_inference(cfg):
    """Read one observation dictionary and save one predicted chunk."""
    observation = torch.load(cfg.input, map_location="cpu", weights_only=True)
    allowed = {"input_image", "z_ctrl_history", "proprio", "prompt", "context", "context_mask"}
    if not isinstance(observation, dict) or set(observation) - allowed:
        raise ValueError(
            f"The input must be an observation dictionary with keys in {sorted(allowed)}."
        )
    if not {"input_image", "z_ctrl_history"} <= observation.keys():
        raise ValueError("The observation requires input_image and z_ctrl_history.")
    setup_logging()
    model = load_inference_model(cfg)
    result = model.infer(
        **observation,
        action_horizon=cfg.action_horizon,
        num_inference_steps=cfg.num_inference_steps,
        sigma_shift=cfg.sigma_shift,
        seed=cfg.seed,
        tiled=cfg.tiled,
    )
    output = Path(cfg.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    return result
