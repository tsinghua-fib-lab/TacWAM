"""VAE tiling and model input placement."""

import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from tacwam.models.wan22.wan_video_vae import WanVideoVAE38
from test_training import model


class PoolingEncoder(nn.Module):
    def encode(self, video, scale):
        return F.avg_pool3d(video, (1, 2, 2))[:, :, ::4]


def small_vae():
    vae = WanVideoVAE38.__new__(WanVideoVAE38)
    nn.Module.__init__(vae)
    vae.model = PoolingEncoder()
    vae.scale = None
    vae.z_dim = 3
    vae.upsampling_factor = 2
    vae.temporal_downsample_factor = 4
    return vae


class VAETests(unittest.TestCase):
    def test_tiled_encoding_matches_full_encoding_for_batches(self):
        vae = small_vae()
        video = torch.randn(2, 3, 9, 8, 12)
        expected = vae.encode(video, device="cpu")
        for stride in ((1, 1), (2, 2)):
            with self.subTest(stride=stride):
                with patch.object(vae, "tiled_encode", wraps=vae.tiled_encode) as encode:
                    actual = vae.encode(
                        video, device="cpu", tiled=True, tile_size=(2, 2), tile_stride=stride
                    )
                torch.testing.assert_close(actual, expected)
                self.assertEqual(encode.call_count, 2)
                for call in encode.call_args_list:
                    self.assertEqual(call.args[-2], (4, 4))
                    self.assertEqual(call.args[-1], tuple(value * 2 for value in stride))

    def test_encoded_latents_follow_model_dtype(self):
        m = model().to(dtype=torch.float64)
        m.vae = small_vae()
        video = torch.randn(1, 3, 9, 8, 12)
        for tiled in (False, True):
            with self.subTest(tiled=tiled):
                latent = m._encode_video_latents(video, tiled=tiled)
                self.assertEqual(latent.dtype, m.torch_dtype)
                self.assertEqual(latent.device, m.device)
