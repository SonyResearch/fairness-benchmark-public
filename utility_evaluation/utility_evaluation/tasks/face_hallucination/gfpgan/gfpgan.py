# ©2024 Sony AI America, Inc.
# All rights reserved.

import os
import math
import torch
from basicsr.utils.registry import ARCH_REGISTRY
from torch import nn
from torch.nn import functional as F

from utility_evaluation.tasks.face_hallucination.gfpgan.stylegan2 import (
    StyleGAN2GeneratorCSFT,
)

from typing import List, Optional, Tuple


class ResBlock(nn.Module):
    """Residual block with bilinear upsampling or downsampling.

    Adapted from: https://github.com/TencentARC/GFPGAN

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        mode (str): Upsampling ('up') or downsampling ('down') mode. Default is 'down'.
    """

    def __init__(self, in_channels: int, out_channels: int, mode: str = "down") -> None:
        super(ResBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.skip = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        if mode == "down":
            self.scale_factor = 0.5
        elif mode == "up":
            self.scale_factor = 2
        else:
            raise ValueError(
                f"mode: {mode} is not valid. Please choose `down` or " f"`up`."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for ResBlock module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        out = F.leaky_relu_(self.conv1(x), negative_slope=0.2)

        # Upsample or downsample.
        out = F.interpolate(
            out, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        )
        out = F.leaky_relu_(self.conv2(out), negative_slope=0.2)

        # Skip.
        x = F.interpolate(
            x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        )
        skip = self.skip(x)
        out = out + skip
        return out


@ARCH_REGISTRY.register()
class GFPGANv1Clean(nn.Module):
    """The GFPGAN architecture: Unet + StyleGAN2 decoder with SFT.

    It is the clean version without custom compiled CUDA extensions used in StyleGAN2.

    Reference: GFP-GAN: Towards Real-World Blind Face Restoration with Generative
    Facial Prior.

    Adapted from: https://github.com/TencentARC/GFPGAN

    Args:
        out_size (int): The spatial size of outputs.
        num_style_feat (int): Dimension of the style vector. Default is 512.
        channel_multiplier (int): Channel multiplier for large networks of StyleGAN2.
            Default is 2.
        decoder_load_path (str, optional): The path to the pre-trained decoder model
            (usually, the StyleGAN2). Default is None.
        fix_decoder (bool): Whether to fix the decoder. Default is True.
        num_mlp (int): Layer number of MLP style layers. Default is 8.
        input_is_latent (bool): Whether input is latent style. Default is False.
        different_w (bool): Whether to use different latent w for different layers.
            Default is False.
        narrow (float): The narrow ratio for channels. Default is 1.
        sft_half (bool): Whether to apply SFT on half of the input channels.
            Default is False.
    """

    def __init__(
        self,
        out_size: int,
        num_style_feat: int = 512,
        channel_multiplier: int = 1,
        decoder_load_path: Optional[str] = None,
        fix_decoder: bool = True,
        num_mlp: int = 8,
        input_is_latent: bool = False,
        different_w: bool = False,
        narrow: float = 1,
        sft_half: bool = False,
    ):
        super(GFPGANv1Clean, self).__init__()
        self.input_is_latent = input_is_latent
        self.different_w = different_w
        self.num_style_feat = num_style_feat

        # By default, use half (i.e., 0.5) of the input channels.
        unet_narrow = narrow * 0.5
        channels = {
            "4": int(512 * unet_narrow),
            "8": int(512 * unet_narrow),
            "16": int(512 * unet_narrow),
            "32": int(512 * unet_narrow),
            "64": int(256 * channel_multiplier * unet_narrow),
            "128": int(128 * channel_multiplier * unet_narrow),
            "256": int(64 * channel_multiplier * unet_narrow),
            "512": int(32 * channel_multiplier * unet_narrow),
            "1024": int(16 * channel_multiplier * unet_narrow),
        }

        self.log_size = int(math.log(out_size, 2))
        first_out_size = 2 ** (int(math.log(out_size, 2)))

        self.conv_body_first = nn.Conv2d(3, channels[f"{first_out_size}"], 1)

        # Downsample.
        in_channels = channels[f"{first_out_size}"]
        self.conv_body_down = nn.ModuleList()
        for i in range(self.log_size, 2, -1):
            out_channels = channels[f"{2**(i - 1)}"]
            self.conv_body_down.append(ResBlock(in_channels, out_channels, mode="down"))
            in_channels = out_channels

        self.final_conv = nn.Conv2d(in_channels, channels["4"], 3, 1, 1)

        # Upsample.
        in_channels = channels["4"]
        self.conv_body_up = nn.ModuleList()
        for i in range(3, self.log_size + 1):
            out_channels = channels[f"{2**i}"]
            self.conv_body_up.append(ResBlock(in_channels, out_channels, mode="up"))
            in_channels = out_channels

        # To RGB.
        self.toRGB = nn.ModuleList()
        for i in range(3, self.log_size + 1):
            self.toRGB.append(nn.Conv2d(channels[f"{2**i}"], 3, 1))

        if different_w:
            linear_out_channel = (int(math.log(out_size, 2)) * 2 - 2) * num_style_feat
        else:
            linear_out_channel = num_style_feat

        self.final_linear = nn.Linear(channels["4"] * 4 * 4, linear_out_channel)

        # The decoder: StyleGAN2 generator with SFT modulations.
        self.stylegan_decoder = StyleGAN2GeneratorCSFT(
            out_size=out_size,
            num_style_feat=num_style_feat,
            num_mlp=num_mlp,
            channel_multiplier=channel_multiplier,
            narrow=narrow,
            sft_half=sft_half,
        )

        # Load pre-trained StyleGAN2 model if path is given.
        if decoder_load_path is not None:
            if not os.path.isfile(decoder_load_path):
                raise FileNotFoundError(
                    f"decoder_load_path: {decoder_load_path} " f"could not be found."
                )

            try:
                self.stylegan_decoder.load_state_dict(
                    torch.load(
                        decoder_load_path, map_location=lambda storage, loc: storage
                    )["params_ema"]
                )
            except KeyError as e:
                raise KeyError(
                    f"Could not find 'params_ema' key in decoder "
                    f"checkpoint: {str(e)}"
                )

        # Fix decoder params.
        if fix_decoder:
            for _, param in self.stylegan_decoder.named_parameters():
                param.requires_grad = False

        # Scale and shift SFT modulations.
        self.condition_scale = nn.ModuleList()
        self.condition_shift = nn.ModuleList()
        for i in range(3, self.log_size + 1):
            out_channels = channels[f"{2**i}"]
            if sft_half:
                sft_out_channels = out_channels
            else:
                sft_out_channels = out_channels * 2
            self.condition_scale.append(
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, 3, 1, 1),
                    nn.LeakyReLU(0.2, True),
                    nn.Conv2d(out_channels, sft_out_channels, 3, 1, 1),
                )
            )
            self.condition_shift.append(
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, 3, 1, 1),
                    nn.LeakyReLU(0.2, True),
                    nn.Conv2d(out_channels, sft_out_channels, 3, 1, 1),
                )
            )

    def forward(
        self,
        x: torch.Tensor,
        return_latents: bool = False,
        return_rgb: bool = True,
        randomize_noise: bool = True,
        **kwargs,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Forward pass for GFPGANv1Clean.

        Args:
            x (Tensor): Input images.
            return_latents (bool): Whether to return style latents. Default is False.
            return_rgb (bool): Whether return intermediate rgb images. Default is True.
            randomize_noise (bool): Randomize noise, used when 'noise' is False.
                Default is True.
        """
        conditions = []
        unet_skips: List[torch.Tensor] = []
        out_rgbs = []

        # Encoder.
        feat = F.leaky_relu_(self.conv_body_first(x), negative_slope=0.2)
        for i in range(self.log_size - 2):
            feat = self.conv_body_down[i](feat)
            unet_skips.insert(0, feat)
        feat = F.leaky_relu_(self.final_conv(feat), negative_slope=0.2)

        # Style code.
        style_code = self.final_linear(feat.view(feat.size(0), -1))
        if self.different_w:
            style_code = style_code.view(style_code.size(0), -1, self.num_style_feat)

        # Decode.
        for i in range(self.log_size - 2):
            # add unet skip
            feat = feat + unet_skips[i]
            # ResUpLayer
            feat = self.conv_body_up[i](feat)
            # generate scale and shift for SFT layers
            scale = self.condition_scale[i](feat)
            conditions.append(scale.clone())
            shift = self.condition_shift[i](feat)
            conditions.append(shift.clone())
            # generate rgb images
            if return_rgb:
                out_rgbs.append(self.toRGB[i](feat))

        # Decoder.
        image, _ = self.stylegan_decoder(
            [style_code],
            conditions,
            return_latents=return_latents,
            input_is_latent=self.input_is_latent,
            randomize_noise=randomize_noise,
        )
        return image, out_rgbs
