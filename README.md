# TacWAM

**TacWAM: Anchor-Guided World Action Model with Mechanics-Aware Tactile Prediction** combines vision, touch, language and robot state to predict action chunks and future tactile states.

Training has two stages:

1. **SAF pretraining** learns a shared representation from bilateral tactile images, force fields and deformation flow. Reconstructing contact mechanics signals grounds this representation in touch.
2. **Joint training** learns visual, action and tactile experts together. Tactile history provides contact context, and anchor-guided attention connects future predictions to current visual and tactile observations. The SAF encoder and decoder provide tactile representations and reconstruction supervision.

## Install

Use Python 3.10 or 3.11 and a PyTorch build for your device. Run commands from the repository root:

```bash
python -m pip install -e .
python -m pip install -e '.[distributed]'  # multi-GPU training
```

To try a CPU example with synthetic inputs:

```bash
python scripts/smoke_test.py
```

## Prepare pretrained components

The model uses Wan2.2-TI2V-5B, its VAE and UMT5. Set the model cache and prepare the initialization backbone:

```bash
export TACWAM_MODEL_BASE_PATH=/path/to/model_cache
export TACWAM_DOWNLOAD_SOURCE=huggingface
python scripts/prepare_backbone.py \
  --model-config configs/model/tacwam.yaml \
  --output checkpoints/action_dit.pt
```

## Train

Connect your own Dataset or DataLoader through `data._target_`. The [synthetic datasets](src/tacwam/datasets/synthetic.py) show sample dictionaries. Your adapter handles preprocessing and normalization.

Pretrain SAF:

```bash
bash scripts/train.sh saf 1 \
  data._target_=my_project.data.SAFDataset \
  +data.root=/path/to/data \
  output_dir=outputs/saf
```

Train TacWAM with the SAF checkpoint:

```bash
bash scripts/train.sh tacwam 1 \
  data._target_=my_project.data.JointDataset \
  +data.root=/path/to/data \
  stage1_checkpoint=/path/to/saf.pt \
  action_backbone=checkpoints/action_dit.pt \
  output_dir=outputs/tacwam
```

Replace the dataset class and arguments with your adapter. The number after the stage selects the GPU count. Defaults are in [train_saf.yaml](configs/train_saf.yaml) and [train_tacwam.yaml](configs/train_tacwam.yaml).

## Inference

Create an observation dictionary using [make_observation.py](examples/make_observation.py) as a template, then load your SAF and joint-training checkpoints:

```bash
python scripts/infer.py \
  stage1_checkpoint=/path/to/saf.pt \
  checkpoint=/path/to/tacwam.pt \
  input=/path/to/observation.pt \
  output=outputs/prediction.pt
```

Inference returns a normalized action chunk and predicted tactile latents, keeping the observed tactile anchor fixed during sampling. Apply your action normalization inverse before using the actions. Sampling settings are in [infer.yaml](configs/infer.yaml).

## Paper ablations

The three cumulative ablations share the model and training/inference entry points. Add one selection to the command:

| Selection | Paper setting | Change |
|---|---|---|
| `ablation=no_history` | w/o History | Remove tactile-history conditioning and its contact-event objective. |
| `ablation=no_history_attn_at` | w/o History + Attn-AT | Additionally let actions attend to the full tactile sequence. |
| `ablation=no_history_attn_vt` | w/o History + Attn-VT | Additionally enable bidirectional visual/tactile attention, retaining the observed anchors. |

## Citation and license

See [CITATION.cff](CITATION.cff) for citation information. TacWAM additions are MIT-licensed; [LICENSE](LICENSE), [NOTICE.md](NOTICE.md) and [LICENSES](LICENSES) contain license terms and attribution.
