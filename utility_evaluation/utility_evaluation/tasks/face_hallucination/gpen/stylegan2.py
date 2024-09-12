# ©2024 Sony AI America, Inc.
# All rights reserved.

import math
import random
import itertools

import torch
from torch import nn

from utility_evaluation.tasks.face_encoding.utils.stylegan2.op.fused_act import (
    FusedLeakyReLU,
)
from utility_evaluation.tasks.face_encoding.utils.stylegan2.model import (
    PixelNorm,
    EqualLinear,
    ModulatedConv2d,
    ConstantInput,
    ToRGB,
    ConvLayer,
)

from typing import Optional, List, Union, Tuple, Any


class NoiseInjection(nn.Module):
    """Applies noise to the input image.

    Adapted from: https://github.com/yangxy/GPEN

    Args:
        isconcat (bool): If True, concatenates the input image with the weighted noise
            tensor. If False, the noise is added to the input image. Default is True.
    """

    def __init__(self, isconcat: bool = True):
        super().__init__()

        self.isconcat = isconcat
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(
        self, image: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass of the noise injection module.

        Args:
            image (torch.Tensor): Input image tensor.
            noise (torch.Tensor): Noise tensor with the same shape as the input image
                tensor. If None, a new tensor with normal distribution is created and
                used as  noise. Default is None.

        Returns:
            torch.Tensor: Output tensor with noise applied.
        """
        if noise is None:
            batch, channel, height, width = image.shape
            noise = image.new_empty(batch, channel, height, width).normal_()

        if self.isconcat:
            return torch.cat((image, self.weight * noise), dim=1)
        else:
            return image + self.weight * noise


class StyledConv(nn.Module):
    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        kernel_size: int,
        style_dim: int,
        upsample: bool = False,
        blur_kernel: Optional[List[int]] = None,
        demodulate: bool = True,
        isconcat: bool = True,
    ):
        """A convolutional block with modulation, noise injection, activation, and
        optionally upsampling/downsampling.

        Adapted from: https://github.com/yangxy/GPEN

        Args:
            in_channel (int): Number of channels in the input tensor.
            out_channel (int): Number of channels produced by the convolution.
            kernel_size (int): Size of the convolving kernel.
            style_dim (int): Dimension of the style vector.
            upsample (bool, optional): If True, applies upsampling to the input tensor.
                Default is False.
            blur_kernel (List[int], optional): Kernel for blurring during upsampling.
                Default is [1, 3, 3, 1].
            demodulate (bool, optional): If True, applies weight demodulation.
                Default is True.
            isconcat (bool): If True, concatenates the input image with the weighted
                noise tensor. If False, the noise is added to the input image. Default
                is True.
        """
        super().__init__()

        if blur_kernel is None:
            blur_kernel = [1, 3, 3, 1]

        self.conv = ModulatedConv2d(
            in_channel,
            out_channel,
            kernel_size,
            style_dim,
            upsample=upsample,
            blur_kernel=blur_kernel,
            demodulate=demodulate,
        )

        self.noise = NoiseInjection(isconcat)

        feat_multiplier = 2 if isconcat else 1
        self.activate = FusedLeakyReLU(out_channel * feat_multiplier)

    def forward(
        self, x: torch.Tensor, style: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass of the styled convolutional block.

        Args:
            x (torch.Tensor): Input tensor.
            style (torch.Tensor): Style tensor.
            noise (torch.Tensor, optional): Noise tensor. If not given, it is generated
                randomly. Default is None.

        Returns:
            torch.Tensor: Output tensor.
        """
        out = self.conv(x, style)
        out = self.noise(out, noise=noise)
        out = self.activate(out)
        return out


class Generator(nn.Module):
    def __init__(
        self,
        size: int,
        style_dim: int,
        n_mlp: int,
        channel_multiplier: int = 2,
        blur_kernel: Optional[List[int]] = None,
        lr_mlp: float = 0.01,
        isconcat: bool = True,
        narrow: float = 1,
    ):
        """Generator module for the StyleGAN2 model.

        Adapted from: https://github.com/yangxy/GPEN

        Args:
            size (int): Spatial resolution of the output image.
            style_dim (int): Dimensionality of the style input.
            n_mlp (int): Number of MLP layers in the style encoder.
            channel_multiplier (int, optional): Channel multiplier for intermediate
                layers. Default is 2.
            blur_kernel (List[int], optional): Kernel used for upsampling.
                Default is [1, 3, 3, 1].
            lr_mlp (float, optional): Learning rate multiplier for MLP layers.
                Default is 0.01.
            isconcat (bool): If True, concatenates the input image with the weighted
                noise tensor. If False, the noise is added to the input image. Default
                is True.
            narrow (float): The narrow ratio for channels. Default is 1.
        """
        super().__init__()

        if blur_kernel is None:
            blur_kernel = [1, 3, 3, 1]

        self.size = size
        self.n_mlp = n_mlp
        self.style_dim = style_dim
        self.feat_multiplier = 2 if isconcat else 1

        layers: List[Any] = [PixelNorm()]

        for i in range(n_mlp):
            layers.append(
                EqualLinear(
                    style_dim, style_dim, lr_mul=lr_mlp, activation="fused_lrelu"
                )
            )

        self.style = nn.Sequential(*layers)

        self.channels = {
            4: int(512 * narrow),
            8: int(512 * narrow),
            16: int(512 * narrow),
            32: int(512 * narrow),
            64: int(256 * channel_multiplier * narrow),
            128: int(128 * channel_multiplier * narrow),
            256: int(64 * channel_multiplier * narrow),
            512: int(32 * channel_multiplier * narrow),
            1024: int(16 * channel_multiplier * narrow),
            2048: int(8 * channel_multiplier * narrow),
        }

        self.input = ConstantInput(self.channels[4])
        self.conv1 = StyledConv(
            self.channels[4],
            self.channels[4],
            3,
            style_dim,
            blur_kernel=blur_kernel,
            isconcat=isconcat,
        )
        self.to_rgb1 = ToRGB(
            self.channels[4] * self.feat_multiplier, style_dim, upsample=False
        )

        self.log_size = int(math.log(size, 2))

        self.convs = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.to_rgbs = nn.ModuleList()

        in_channel = self.channels[4]

        for i in range(3, self.log_size + 1):
            out_channel = self.channels[2**i]

            self.convs.append(
                StyledConv(
                    in_channel * self.feat_multiplier,
                    out_channel,
                    3,
                    style_dim,
                    upsample=True,
                    blur_kernel=blur_kernel,
                    isconcat=isconcat,
                )
            )

            self.convs.append(
                StyledConv(
                    out_channel * self.feat_multiplier,
                    out_channel,
                    3,
                    style_dim,
                    blur_kernel=blur_kernel,
                    isconcat=isconcat,
                )
            )

            self.to_rgbs.append(ToRGB(out_channel * self.feat_multiplier, style_dim))

            in_channel = out_channel

        self.n_latent = self.log_size * 2 - 2

    def make_noise(self) -> List[torch.Tensor]:
        """Generates a list of noise tensors for each layer in the generator.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Returns:
            A list of torch Tensors representing the noise inputs to each layer
            in the generator.
        """
        device = self.input.input.device

        noises = [torch.randn(1, 1, 2**2, 2**2, device=device)]

        for i in range(3, self.log_size + 1):
            for _ in range(2):
                noises.append(torch.randn(1, 1, 2**i, 2**i, device=device))
        return noises

    def mean_latent(self, n_latent: int) -> torch.Tensor:
        """Generate the mean latent vector from a batch of randomly sampled latent
        vectors.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            n_latent (int): Number of latent vectors in the batch.

        Returns:
            torch.Tensor: Mean latent vector of shape (1, style_dim).
        """
        latent_in = torch.randn(
            n_latent, self.style_dim, device=self.input.input.device
        )
        latent = self.style(latent_in).mean(0, keepdim=True)
        return latent

    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the style tensor for a given input tensor.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): The input tensor for which to generate the style tensor.

        Returns:
            torch.Tensor: The style tensor generated from the input tensor.
        """
        return self.style(x)

    def forward(
        self,
        styles: Union[List[torch.Tensor], torch.Tensor],
        return_latents: bool = False,
        inject_index: Optional[int] = None,
        truncation: float = 1,
        truncation_latent: Optional[torch.Tensor] = None,
        input_is_latent: bool = False,
        noise: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass of the StyleGAN2 generator.

        Args:
            styles (Union[List[torch.Tensor], torch.Tensor]): Input tensor or list of
                input tensors to the StyleGAN2 Generator. If `input_is_latent` is
                True, then `styles` should be a latent code tensor of shape
                `(batch_size, self.style_dim)`. Otherwise, it should be a list of
                style tensors of shape `(batch_size, self.style_dim)` for each image
                in the batch.
            return_latents (bool): If True, return the latent tensor `latent`.
            inject_index (int, optional): Index of the layer to perform the style
                mixing with another latent code. If None, randomly choose a layer to
                inject at. Defaults to None.
            truncation (float): Truncation factor. Default is 1.
            truncation_latent (torch.Tensor, optional): Latent code used for
                truncation. If None, use the average latent code. Default is None.
            input_is_latent (bool): If True, input is already a latent code tensor of
                shape `(batch_size, self.style_dim)`. Default is False.
            noise (List[Optional[torch.Tensor]], optional): List of noise tensors of
                shape `(batch_size, 1, height, width)`. If None, generate new noise
                tensors. If randomize_noise is False, use pre-initialized noise
                tensors. Default is None.

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: Generated image tensor and the
                latent tensor (if `return_latents` is True).
        """
        if not input_is_latent:
            styles = [self.style(s) for s in styles]

        if noise is None:
            noise = []
            batch = styles[0].shape[0]
            for i in range(self.n_mlp + 1):
                size = 2 ** (i + 2)
                noise.append(
                    torch.randn(
                        batch, self.channels[size], size, size, device=styles[0].device
                    )
                )

        if truncation < 1:
            style_t = []

            for style in styles:
                style_t.append(
                    truncation_latent + truncation * (style - truncation_latent)
                )

            styles = style_t

        if len(styles) < 2:
            inject_index = self.n_latent

            latent = styles[0].unsqueeze(1).repeat(1, inject_index, 1)

        else:
            if inject_index is None:
                inject_index = random.randint(1, self.n_latent - 1)

            latent = styles[0].unsqueeze(1).repeat(1, inject_index, 1)
            latent2 = styles[1].unsqueeze(1).repeat(1, self.n_latent - inject_index, 1)

            latent = torch.cat([latent, latent2], 1)

        out = self.input(latent)
        out = self.conv1(out, latent[:, 0], noise=noise[0])

        skip = self.to_rgb1(out, latent[:, 1])

        i = 1
        for conv1, conv2, noise1, noise2, to_rgb in zip(
            self.convs[::2], self.convs[1::2], noise[1::2], noise[2::2], self.to_rgbs
        ):
            out = conv1(out, latent[:, i], noise=noise1)
            out = conv2(out, latent[:, i + 1], noise=noise2)
            skip = to_rgb(out, latent[:, i + 2], skip)

            i += 2

        image = skip

        if return_latents:
            return image, latent

        else:
            return image, None


class FullGenerator(nn.Module):
    def __init__(
        self,
        size: int,
        style_dim: int,
        n_mlp: int,
        channel_multiplier: int = 2,
        blur_kernel: Optional[List[int]] = None,
        lr_mlp: float = 0.01,
        isconcat: bool = True,
        narrow: float = 1,
    ):
        """Generator module for the StyleGAN2 model.

        Adapted from: https://github.com/yangxy/GPEN

        Args:
            size (int): Spatial resolution of the output image.
            style_dim (int): Dimensionality of the style input.
            n_mlp (int): Number of MLP layers in the style encoder.
            channel_multiplier (int, optional): Channel multiplier for intermediate
                layers. Default is 2.
            blur_kernel (List[int], optional): Kernel used for upsampling.
                Default is [1, 3, 3, 1].
            lr_mlp (float, optional): Learning rate multiplier for MLP layers.
                Default is 0.01.
            isconcat (bool): If True, concatenates the input image with the weighted
                noise tensor. If False, the noise is added to the input image. Default
                is True.
            narrow (float): The narrow ratio for channels. Default is 1.
        """
        super().__init__()
        channels = {
            4: int(512 * narrow),
            8: int(512 * narrow),
            16: int(512 * narrow),
            32: int(512 * narrow),
            64: int(256 * channel_multiplier * narrow),
            128: int(128 * channel_multiplier * narrow),
            256: int(64 * channel_multiplier * narrow),
            512: int(32 * channel_multiplier * narrow),
            1024: int(16 * channel_multiplier * narrow),
            2048: int(8 * channel_multiplier * narrow),
        }

        self.log_size = int(math.log(size, 2))
        self.generator = Generator(
            size,
            style_dim,
            n_mlp,
            channel_multiplier=channel_multiplier,
            blur_kernel=blur_kernel,
            lr_mlp=lr_mlp,
            isconcat=isconcat,
            narrow=narrow,
        )

        conv = [ConvLayer(3, channels[size], 1)]
        self.ecd0 = nn.Sequential(*conv)
        in_channel = channels[size]

        self.names = ["ecd%d" % i for i in range(self.log_size - 1)]
        for i in range(self.log_size, 2, -1):
            out_channel = channels[2 ** (i - 1)]
            conv = [ConvLayer(in_channel, out_channel, 3, downsample=True)]
            setattr(self, self.names[self.log_size - i + 1], nn.Sequential(*conv))
            in_channel = out_channel
        self.final_linear = nn.Sequential(
            EqualLinear(channels[4] * 4 * 4, style_dim, activation="fused_lrelu")
        )

    def forward(
        self,
        inputs: torch.Tensor,
        return_latents: bool = False,
        inject_index: Optional[int] = None,
        truncation: float = 1,
        truncation_latent: Optional[torch.Tensor] = None,
        input_is_latent: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass of the FullGenerator module.

        Args:
            inputs (torch.Tensor): Input tensor of shape (batch_size, style_dim) if
                input_is_latent is True, or (batch_size, num_channels, height, width)
                otherwise.
            return_latents (bool, optional): If True, returns a tuple containing the
                output image and the latent tensor. Default is False.
            inject_index (int, optional): If not None, controls the strength of
                noise injection. Default is None.
            truncation (float, optional): Truncation factor for the style vector.
                Default is 1.
            truncation_latent (torch.Tensor, optional): Truncation tensor for the
                style vector. Default is None.
            input_is_latent (bool, optional): If True, assumes that the input tensor
                is a latent code instead of an image. Default is False.

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: Generated image tensor and the
                latent tensor (if `return_latents` is True).
        """
        noise = []
        for i in range(self.log_size - 1):
            ecd = getattr(self, self.names[i])
            inputs = ecd(inputs)
            noise.append(inputs)

        inputs = inputs.view(inputs.shape[0], -1)
        outs = self.final_linear(inputs)

        noise = list(
            itertools.chain.from_iterable(itertools.repeat(x, 2) for x in noise)
        )[::-1]
        outs = self.generator(
            [outs],
            return_latents,
            inject_index,
            truncation,
            truncation_latent,
            input_is_latent,
            noise=noise[1:],
        )
        return outs


class FullGenerator_SR(nn.Module):
    def __init__(
        self,
        in_size: int,
        out_size: int,
        style_dim: int,
        n_mlp: int,
        channel_multiplier: int = 2,
        blur_kernel: Optional[List[int]] = None,
        lr_mlp: float = 0.01,
        isconcat: bool = True,
        narrow: float = 1,
    ):
        """Generator module for the StyleGAN2 model super resolution.

        Adapted from: https://github.com/yangxy/GPEN

        Args:
            in_size (int): The size of the input image (in pixels).
            out_size (int): The size of the output image (in pixels).
            style_dim (int): The dimensionality of the style vector.
            n_mlp (int): The number of MLP layers in the StyleGAN2-ADA generator.
            channel_multiplier (int, optional): The channel multiplier to use for the
                generator's convolutional layers. Default is 2.
            blur_kernel (list[int], optional): The kernel to use for the generator's
                blurring operations. Default is [1, 3, 3, 1].
            lr_mlp (float, optional): The learning rate multiplier to use for the
                generator's MLP layers. Default is 0.01.
            isconcat (bool, optional): Whether to concatenate or add the noise to the
                intermediate feature maps. Default is True.
            narrow (float, optional): A factor by which to narrow the number of channels
                in each layer of the generator. Default is 1.
        """
        super().__init__()
        channels = {
            4: int(512 * narrow),
            8: int(512 * narrow),
            16: int(512 * narrow),
            32: int(512 * narrow),
            64: int(256 * channel_multiplier * narrow),
            128: int(128 * channel_multiplier * narrow),
            256: int(64 * channel_multiplier * narrow),
            512: int(32 * channel_multiplier * narrow),
            1024: int(16 * channel_multiplier * narrow),
            2048: int(8 * channel_multiplier * narrow),
        }

        self.log_insize = int(math.log(in_size, 2))
        self.log_outsize = int(math.log(out_size, 2))
        self.generator = Generator(
            out_size,
            style_dim,
            n_mlp,
            channel_multiplier=channel_multiplier,
            blur_kernel=blur_kernel,
            lr_mlp=lr_mlp,
            isconcat=isconcat,
            narrow=narrow,
        )

        conv = [ConvLayer(3, channels[in_size], 1)]
        self.ecd0 = nn.Sequential(*conv)
        in_channel = channels[in_size]

        self.names = ["ecd%d" % i for i in range(self.log_insize - 1)]
        for i in range(self.log_insize, 2, -1):
            out_channel = channels[2 ** (i - 1)]
            conv = [ConvLayer(in_channel, out_channel, 3, downsample=True)]
            setattr(self, self.names[self.log_insize - i + 1], nn.Sequential(*conv))
            in_channel = out_channel
        self.final_linear = nn.Sequential(
            EqualLinear(channels[4] * 4 * 4, style_dim, activation="fused_lrelu")
        )

    def forward(
        self,
        inputs: torch.Tensor,
        return_latents: bool = False,
        inject_index: Optional[int] = None,
        truncation: float = 1,
        truncation_latent: Optional[torch.Tensor] = None,
        input_is_latent: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass of the FullGenerator super resolution module.

        Args:
            inputs (torch.Tensor): Input tensor of shape (batch_size, style_dim) if
                input_is_latent is True, or (batch_size, num_channels, height, width)
                otherwise.
            return_latents (bool, optional): If True, returns a tuple containing the
                output image and the latent tensor. Default is False.
            inject_index (int, optional): If not None, controls the strength of
                noise injection. Default is None.
            truncation (float, optional): Truncation factor for the style vector.
                Default is 1.
            truncation_latent (torch.Tensor, optional): Truncation tensor for the
                style vector. Default is None.
            input_is_latent (bool, optional): If True, assumes that the input tensor
                is a latent code instead of an image. Default is False.

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: Generated image tensor and the
                latent tensor (if `return_latents` is True).
        """
        noise: List[Any] = []
        for i in range(self.log_outsize - self.log_insize):
            noise.append(None)
        for i in range(self.log_insize - 1):
            ecd = getattr(self, self.names[i])
            inputs = ecd(inputs)
            noise.append(inputs)

        inputs = inputs.view(inputs.shape[0], -1)
        outs = self.final_linear(inputs)

        noise = list(
            itertools.chain.from_iterable(itertools.repeat(x, 2) for x in noise)
        )[::-1]
        image, latent = self.generator(
            [outs],
            return_latents,
            inject_index,
            truncation,
            truncation_latent,
            input_is_latent,
            noise=noise[1:],
        )
        return image, latent
