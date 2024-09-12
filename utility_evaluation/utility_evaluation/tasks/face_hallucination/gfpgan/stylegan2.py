# ©2024 Sony AI America, Inc.
# All rights reserved.

import math
import random
import torch
from basicsr.archs.arch_util import default_init_weights
from basicsr.utils.registry import ARCH_REGISTRY
from torch import nn
from torch.nn import functional as F

from typing import Optional, List, Tuple, Union


class NormStyleCode(nn.Module):
    """NormStyleCode module.

    Adapted from: https://github.com/TencentARC/GFPGAN
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the style codes.

        Args:
            x (torch.Tensor): Style codes with shape (b, c).

        Returns:
            torch.Tensor: Normalized tensor.
        """
        return x * torch.rsqrt(torch.mean(x**2, dim=1, keepdim=True) + 1e-8)


class ModulatedConv2d(nn.Module):
    """Modulated 2d convolution used in StyleGAN2.

    There is no bias in ModulatedConv2d.

    Adapted from: https://github.com/TencentARC/GFPGAN

    Args:
        in_channels (int): Channel number of the input.
        out_channels (int): Channel number of the output.
        kernel_size (int): Size of the convolving kernel.
        num_style_feat (int): Channel number of style features.
        demodulate (bool): Whether to demodulate in the conv layer. Default is True.
        sample_mode (str, optional): Indicating 'upsample', 'downsample' or None.
            Default is None.
        eps (float): A value added to the denominator for numerical stability.
            Default is 1e-8.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        num_style_feat: int,
        demodulate: bool = True,
        sample_mode: Optional[str] = None,
        eps: float = 1e-8,
    ) -> None:
        super(ModulatedConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.demodulate = demodulate
        self.sample_mode = sample_mode
        self.eps = eps

        # modulation inside each modulated conv
        self.modulation = nn.Linear(num_style_feat, in_channels, bias=True)
        # initialization
        default_init_weights(
            self.modulation,
            scale=1,
            bias_fill=1,
            a=0,
            mode="fan_in",
            nonlinearity="linear",
        )

        self.weight = nn.Parameter(
            torch.randn(1, out_channels, in_channels, kernel_size, kernel_size)
            / math.sqrt(in_channels * kernel_size**2)
        )
        self.padding = kernel_size // 2

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """Perform forward pass of ModulatedConv2d module.

        Args:
            x (torch.Tensor): Tensor with shape (b, c, h, w).
            style (torch.Tensor): Tensor with shape (b, num_style_feat).

        Returns:
            torch.Tensor: Modulated tensor after convolution.
        """
        b, c, h, w = x.shape  # c = c_in
        # weight modulation
        style = self.modulation(style).view(b, 1, c, 1, 1)
        # self.weight shape is (1, c_out, c_in, k, k) and style shape is (b, 1, c, 1, 1)
        weight = self.weight * style

        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum([2, 3, 4]) + self.eps)
            weight = weight * demod.view(b, self.out_channels, 1, 1, 1)

        weight = weight.view(
            b * self.out_channels, c, self.kernel_size, self.kernel_size
        )

        if self.sample_mode == "upsample":
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        elif self.sample_mode == "downsample":
            x = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)

        b, c, h, w = x.shape
        x = x.view(1, b * c, h, w)
        # weight shape is (b*c_out, c_in, k, k) and number of groups is b
        out = F.conv2d(x, weight, padding=self.padding, groups=b)
        out = out.view(b, self.out_channels, *out.shape[2:4])
        return out

    def __repr__(self) -> str:
        """Get a string representation of the module.

        Returns:
            str: String representation of the module.
        """
        return (
            f"{self.__class__.__name__}(in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, kernel_size={self.kernel_size}, "
            f"demodulate={self.demodulate}, sample_mode={self.sample_mode})"
        )


class StyleConv(nn.Module):
    """Style convolution used in StyleGAN2.

    Adapted from: https://github.com/TencentARC/GFPGAN

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Kernel size.
        num_style_feat (int): Number of style features.
        demodulate (bool): Whether to demodulate in the conv layer. Default is True.
        sample_mode (str, optional): Indicating 'upsample', 'downsample' or None.
            Default is None.

    Attributes:
        modulated_conv (ModulatedConv2d): The modulated convolutional layer.
        weight (nn.Parameter): The learnable parameter for noise injection.
        bias (nn.Parameter): The learnable bias parameter for the output tensor.
        activate (nn.LeakyReLU): The activation function.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        num_style_feat: int,
        demodulate: bool = True,
        sample_mode: Optional[str] = None,
    ) -> None:
        super(StyleConv, self).__init__()
        self.modulated_conv = ModulatedConv2d(
            in_channels,
            out_channels,
            kernel_size,
            num_style_feat,
            demodulate=demodulate,
            sample_mode=sample_mode,
        )
        self.weight = nn.Parameter(torch.zeros(1))  # for noise injection
        self.bias = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        self.activate = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(
        self, x: torch.Tensor, style: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Perform forward pass of StyleConv module.

        Args:
            x (torch.Tensor): Input tensor with shape of
                (batch_size, in_channels, height, width).
            style (torch.Tensor): Style tensor with shape of
                (batch_size, num_style_feat).
            noise (torch.Tensor): Noise tensor with shape of (batch_size,
                1, height, width). Default: None.

        Returns:
            torch.Tensor: Output tensor with shape of (batch_size, out_channels,
                height, width).
        """
        out = self.modulated_conv(x, style) * 2**0.5  # for conversion
        # Noise injection.
        if noise is None:
            b, _, h, w = out.shape
            noise = out.new_empty(b, 1, h, w).normal_()
        out = out + self.weight * noise
        # add bias
        out = out + self.bias
        # activation
        out = self.activate(out)
        return out


class ToRGB(nn.Module):
    """To RGB (image space) from features.

    Adapted from: https://github.com/TencentARC/GFPGAN

    Args:
        in_channels (int):  Number of input channels.
        num_style_feat (int): Dimension of the style vector.
        upsample (bool): Whether to apply upsampling. Default is True.
    """

    def __init__(
        self, in_channels: int, num_style_feat: int, upsample: bool = True
    ) -> None:
        super(ToRGB, self).__init__()
        self.upsample = upsample
        self.modulated_conv = ModulatedConv2d(
            in_channels,
            3,
            kernel_size=1,
            num_style_feat=num_style_feat,
            demodulate=False,
            sample_mode=None,
        )
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, x, style, skip=None) -> torch.Tensor:
        """Forward pass of ToRGB module.

        Args:
            x (torch.Tensor): Feature tensor with shape (b, c, h, w).
            style (torch.Tensor): Tensor with shape (b, num_style_feat).
            skip (torch.Tensor): Base/skip tensor. Default is None.

        Returns:
            torch.Tensor: RGB images.
        """
        out = self.modulated_conv(x, style)
        out = out + self.bias
        if skip is not None:
            if self.upsample:
                skip = F.interpolate(
                    skip, scale_factor=2, mode="bilinear", align_corners=False
                )
            out = out + skip
        return out


class ConstantInput(nn.Module):
    """Constant input module.

    Adapted from: https://github.com/TencentARC/GFPGAN

    Args:
        num_channel (int): Number of constant input channels.
        size (int): Spatial size of constant input.
    """

    def __init__(self, num_channel: int, size: int) -> None:
        super(ConstantInput, self).__init__()
        self.weight = nn.Parameter(torch.randn(1, num_channel, size, size))

    def forward(self, batch_size: int) -> torch.Tensor:
        """Forward pass of ConstantInput module, i.e., generate a tensor of constant
        input.

        Args:
            batch_size (int): The batch size of the output tensor.

        Returns:
            torch.Tensor: A tensor of constant input with shape (batch, num_channel,
                size, size).
        """
        out = self.weight.repeat(batch_size, 1, 1, 1)
        return out


@ARCH_REGISTRY.register()
class StyleGAN2GeneratorClean(nn.Module):
    """Clean version of StyleGAN2 Generator.

    Adapted from: https://github.com/TencentARC/GFPGAN

    Args:
        out_size (int): Spatial size of outputs.
        num_style_feat (int): Dimension of the style vector. Default is 512.
        num_mlp (int): Number of MLP style layers. Default is 8.
        channel_multiplier (int): Channel multiplier for large networks of StyleGAN2.
            Default is 2.
        narrow (float): Narrow ratio for channels. Default is 1.0.
    """

    def __init__(
        self,
        out_size: int,
        num_style_feat: int = 512,
        num_mlp: int = 8,
        channel_multiplier: int = 2,
        narrow: float = 1,
    ) -> None:
        super(StyleGAN2GeneratorClean, self).__init__()
        self.num_style_feat = num_style_feat
        style_mlp_layers: List[nn.Module] = [NormStyleCode()]
        for i in range(num_mlp):
            style_mlp_layers.extend(
                [
                    nn.Linear(num_style_feat, num_style_feat, bias=True),
                    nn.LeakyReLU(negative_slope=0.2, inplace=True),
                ]
            )
        self.style_mlp = nn.Sequential(*style_mlp_layers)

        default_init_weights(
            self.style_mlp,
            scale=1,
            bias_fill=0,
            a=0.2,
            mode="fan_in",
            nonlinearity="leaky_relu",
        )

        channels = {
            "4": int(512 * narrow),
            "8": int(512 * narrow),
            "16": int(512 * narrow),
            "32": int(512 * narrow),
            "64": int(256 * channel_multiplier * narrow),
            "128": int(128 * channel_multiplier * narrow),
            "256": int(64 * channel_multiplier * narrow),
            "512": int(32 * channel_multiplier * narrow),
            "1024": int(16 * channel_multiplier * narrow),
        }
        self.channels = channels

        self.constant_input = ConstantInput(channels["4"], size=4)
        self.style_conv1 = StyleConv(
            channels["4"],
            channels["4"],
            kernel_size=3,
            num_style_feat=num_style_feat,
            demodulate=True,
            sample_mode=None,
        )
        self.to_rgb1 = ToRGB(channels["4"], num_style_feat, upsample=False)

        self.log_size = int(math.log(out_size, 2))
        self.num_layers = (self.log_size - 2) * 2 + 1
        self.num_latent = self.log_size * 2 - 2

        self.style_convs = nn.ModuleList()
        self.to_rgbs = nn.ModuleList()
        self.noises = nn.Module()

        in_channels = channels["4"]

        for layer_idx in range(self.num_layers):
            resolution = 2 ** ((layer_idx + 5) // 2)
            shape = [1, 1, resolution, resolution]
            self.noises.register_buffer(f"noise{layer_idx}", torch.randn(*shape))

        for i in range(3, self.log_size + 1):
            out_channels = channels[f"{2**i}"]
            self.style_convs.append(
                StyleConv(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    num_style_feat=num_style_feat,
                    demodulate=True,
                    sample_mode="upsample",
                )
            )
            self.style_convs.append(
                StyleConv(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    num_style_feat=num_style_feat,
                    demodulate=True,
                    sample_mode=None,
                )
            )
            self.to_rgbs.append(ToRGB(out_channels, num_style_feat, upsample=True))
            in_channels = out_channels

    def make_noise(self) -> List[torch.Tensor]:
        """Create a list of noise tensors for noise injection.

        Returns:
            List[torch.Tensor]: A list of noise tensors with increasing spatial sizes.
        """
        device = self.constant_input.weight.device
        noise_list = [torch.randn(1, 1, 4, 4, device=device)]

        for i in range(3, self.log_size + 1):
            for _ in range(2):
                noise_list.append(torch.randn(1, 1, 2**i, 2**i, device=device))
        return noise_list

    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Get the latent representation from the input tensor.

        Args:
            x (torch.Tensor): Input tensor with shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Latent representation tensor with shape (batch_size,
                latent_dim).
        """
        return self.style_mlp(x)

    def mean_latent(self, num_latent: int) -> torch.Tensor:
        """Calculate the mean of latent vectors from randomly generated input.

        Args:
            num_latent (int): Number of latent vectors to generate.

        Returns:
            torch.Tensor: Mean of the generated latent vectors.
        """
        device = self.constant_input.weight.device
        latent_in = torch.randn(num_latent, self.num_style_feat, device=device)
        latent = self.style_mlp(latent_in).mean(0, keepdim=True)
        return latent

    def forward(
        self,
        styles: List[torch.Tensor],
        conditions: Optional[List[torch.Tensor]] = None,
        input_is_latent: bool = False,
        noise: Optional[List[Union[None, torch.Tensor]]] = None,
        randomize_noise: bool = True,
        truncation: float = 1,
        truncation_latent: Optional[torch.Tensor] = None,
        inject_index: Optional[int] = None,
        return_latents: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass for StyleGAN2GeneratorClean module.

        Args:
            styles (List[torch.Tensor]): Sample codes of styles.
            conditions (List[torch.Tensor]), optional: SFT conditions to generators.
                Ignored in the forward pass of the StyleGAN2GeneratorClean module, it
                is only here such that the signature of the forward function of the
                StyleGAN2GeneratorCSFT is compatible.
            input_is_latent (bool): Whether input is latent style. Default is False.
            noise (List[Union[None, torch.Tensor]], optional): Input noise or None.
                Default is None.
            randomize_noise (bool): Randomize noise, used when 'noise' is False.
                Default is True.
            truncation (float): The truncation ratio. Default is 1.
            truncation_latent (torch.Tensor, optional): The truncation latent tensor.
                Default is None.
            inject_index (int, optional): The injection index for mixing noise.
                Default is None.
            return_latents (bool): Whether to return style latents. Default is False.

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: The generated image
                and optional style latents.
        """
        if not input_is_latent:
            styles = [self.style_mlp(s) for s in styles]

        if noise is None:
            if randomize_noise:
                noise = [None] * self.num_layers  # for each style conv layer
            else:  # use the stored noise
                noise = [
                    getattr(self.noises, f"noise{i}") for i in range(self.num_layers)
                ]

        # Style truncation.
        if truncation < 1:
            style_truncation = []
            for style in styles:
                style_truncation.append(
                    truncation_latent + truncation * (style - truncation_latent)
                )
            styles = style_truncation

        # Get style latents with injection.
        latent: Optional[torch.Tensor] = None
        if len(styles) == 1:
            inject_index = self.num_latent

            if styles[0].ndim < 3:
                # Repeat latent code for all the layers.
                latent = styles[0].unsqueeze(1).repeat(1, inject_index, 1)
            else:
                # Used for encoder with different latent code for each layer.
                latent = styles[0]
        elif len(styles) == 2:
            # Mixing noises.
            if inject_index is None:
                inject_index = random.randint(1, self.num_latent - 1)
            latent1 = styles[0].unsqueeze(1).repeat(1, inject_index, 1)
            latent2 = (
                styles[1].unsqueeze(1).repeat(1, self.num_latent - inject_index, 1)
            )
            latent = torch.cat([latent1, latent2], 1)

        # Main generation.
        if latent is None:
            raise ValueError("Latent is None.")
        out = self.constant_input(latent.shape[0])
        out = self.style_conv1(out, latent[:, 0], noise=noise[0])
        skip = self.to_rgb1(out, latent[:, 1])

        i = 1
        for conv1, conv2, noise1, noise2, to_rgb in zip(
            self.style_convs[::2],
            self.style_convs[1::2],
            noise[1::2],
            noise[2::2],
            self.to_rgbs,
        ):
            out = conv1(out, latent[:, i], noise=noise1)
            out = conv2(out, latent[:, i + 1], noise=noise2)
            # Feature back to the RGB space.
            skip = to_rgb(out, latent[:, i + 2], skip)
            i += 2

        image = skip

        if return_latents:
            return image, latent
        else:
            return image, None


class StyleGAN2GeneratorCSFT(StyleGAN2GeneratorClean):
    """StyleGAN2 Generator with SFT modulation (Spatial Feature Transform).

    This is the clean version without custom compiled CUDA extensions used in StyleGAN2.

    Adapted from: https://github.com/TencentARC/GFPGAN

    Args:
        out_size (int): The spatial size of outputs.
        num_style_feat (int): Channel number of style features. Default: 512.
        num_mlp (int): Layer number of MLP style layers. Default: 8.
        channel_multiplier (int): Channel multiplier for large networks of StyleGAN2.
            Default is 2.
        narrow (float): The narrow ratio for channels. Default is 1.
        sft_half (bool): Whether to apply SFT on half of the input channels.
            Default is False.
    """

    def __init__(
        self,
        out_size: int,
        num_style_feat: int = 512,
        num_mlp: int = 8,
        channel_multiplier: int = 2,
        narrow: float = 1,
        sft_half: bool = False,
    ) -> None:
        super(StyleGAN2GeneratorCSFT, self).__init__(
            out_size,
            num_style_feat=num_style_feat,
            num_mlp=num_mlp,
            channel_multiplier=channel_multiplier,
            narrow=narrow,
        )
        self.sft_half = sft_half

    def forward(
        self,
        styles: List[torch.Tensor],
        conditions: Optional[List[torch.Tensor]] = None,
        input_is_latent: bool = False,
        noise: Optional[List[Union[None, torch.Tensor]]] = None,
        randomize_noise: bool = True,
        truncation: float = 1,
        truncation_latent: Optional[torch.Tensor] = None,
        inject_index: Optional[int] = None,
        return_latents: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass for StyleGAN2GeneratorCSFT module.

        Args:
            styles (List[torch.Tensor]): Sample codes of styles.
            conditions (List[torch.Tensor]): SFT conditions to generators. Default is
                None. However, this is match the supertype signature of the
                StyleGAN2GeneratorClean module. If None an error is raised.
            input_is_latent (bool): Whether input is latent style. Default is False.
            noise (List[Union[None, torch.Tensor]], optional): Input noise or None.
                Default is None.
            randomize_noise (bool): Randomize noise, used when 'noise' is False.
                Default is True.
            truncation (float): The truncation ratio. Default is 1.
            truncation_latent (torch.Tensor, optional): The truncation latent tensor.
                Default is None.
            inject_index (int, optional): The injection index for mixing noise.
                Default is None.
            return_latents (bool): Whether to return style latents. Default is False.

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: The generated image
                and optional style latents.
        """
        if conditions is None:
            raise ValueError("conditions should be a list of tensors.")

        if not input_is_latent:
            styles = [self.style_mlp(s) for s in styles]

        if noise is None:
            if randomize_noise:
                noise = [None] * self.num_layers  # for each style conv layer
            else:  # use the stored noise
                noise = [
                    getattr(self.noises, f"noise{i}") for i in range(self.num_layers)
                ]

        # Style truncation.
        if truncation < 1:
            style_truncation = []
            for style in styles:
                style_truncation.append(
                    truncation_latent + truncation * (style - truncation_latent)
                )
            styles = style_truncation

        # Get style latents with injection.
        latent: Optional[torch.Tensor] = None
        if len(styles) == 1:
            inject_index = self.num_latent

            if styles[0].ndim < 3:
                # Repeat latent code for all the layers.
                latent = styles[0].unsqueeze(1).repeat(1, inject_index, 1)
            else:
                # Used for encoder with different latent code for each layer.
                latent = styles[0]
        elif len(styles) == 2:  # mixing noises
            if inject_index is None:
                inject_index = random.randint(1, self.num_latent - 1)
            latent1 = styles[0].unsqueeze(1).repeat(1, inject_index, 1)
            latent2 = (
                styles[1].unsqueeze(1).repeat(1, self.num_latent - inject_index, 1)
            )
            latent = torch.cat([latent1, latent2], 1)

        # Main generation.
        if latent is None:
            raise ValueError("Latent is None.")
        out = self.constant_input(latent.shape[0])
        out = self.style_conv1(out, latent[:, 0], noise=noise[0])
        skip = self.to_rgb1(out, latent[:, 1])

        i = 1
        for conv1, conv2, noise1, noise2, to_rgb in zip(
            self.style_convs[::2],
            self.style_convs[1::2],
            noise[1::2],
            noise[2::2],
            self.to_rgbs,
        ):
            out = conv1(out, latent[:, i], noise=noise1)

            # The conditions may have fewer levels.
            if i < len(conditions):
                # SFT part to combine the conditions.
                if self.sft_half:
                    # Only apply SFT to half of the channels.
                    out_same, out_sft = torch.split(out, int(out.size(1) // 2), dim=1)
                    out_sft = out_sft * conditions[i - 1] + conditions[i]
                    out = torch.cat([out_same, out_sft], dim=1)
                else:
                    # Apply SFT to all the channels.
                    out = out * conditions[i - 1] + conditions[i]

            out = conv2(out, latent[:, i + 1], noise=noise2)
            # Feature back to the RGB space.
            skip = to_rgb(out, latent[:, i + 2], skip)
            i += 2

        image = skip

        if return_latents:
            return image, latent
        else:
            return image, None
