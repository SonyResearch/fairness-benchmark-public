# ©2024 Sony AI America, Inc.
# All rights reserved.

import math
import random
import torch
from torch import nn
from torch.nn import functional as F

from utility_evaluation.tasks.face_encoding.utils.stylegan2.op.fused_act import (
    FusedLeakyReLU,
    fused_leaky_relu,
)
from utility_evaluation.tasks.face_encoding.utils.stylegan2.op.upfirdn2d import (
    upfirdn2d,
)

from typing import Union, Tuple, List, Optional, Any


class PixelNorm(nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x: torch.Tensor) -> torch.Tensor:
        """Normalize the feature vector for each pixel.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): input tensor with shape (batch_size, num_channels,
                height, width)

        Returns:
            torch.Tensor with same shape as input, but with each feature vector
                normalized per pixel.
        """
        return x * torch.rsqrt(torch.mean(x**2, dim=1, keepdim=True) + 1e-8)


def make_kernel(kernel: List[int]) -> torch.Tensor:
    """Takes a 1D or 2D kernel as input and returns a normalized 2D kernel.
    If the input is a 1D kernel, it is converted to a 2D kernel.

    Adapted from: https://github.com/omertov/encoder4editing/blob/main/
    models/stylegan2/model.py

    Args:
        kernel (List[int]): The kernel to use for blurring.

    Returns:
        A normalized 2D kernel.
    """
    k = torch.tensor(kernel, dtype=torch.float32)

    if k.ndim == 1:
        k = k[None, :] * k[:, None]

    k /= k.sum()
    return k


class Upsample(nn.Module):
    def __init__(self, kernel: List[int], factor: int = 2):
        """Upsample 2D input tensor by a factor of 2 using a given kernel.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            kernel (List[int]): The kernel to use for the upsample operation.
            factor (int, optional): The factor by which to upsample the input.
                Default is 2.
        """
        super().__init__()

        self.factor = factor
        k = make_kernel(kernel) * (factor**2)
        self.register_buffer("kernel", k)

        p = k.shape[0] - factor

        pad0 = (p + 1) // 2 + factor - 1
        pad1 = p // 2

        self.pad = (pad0, pad1)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass of the upsample module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            input (torch.Tensor): Input tensor to be upsampled.

        Returns:
            torch.Tensor: Upsampled output tensor.
        """
        out = upfirdn2d(input, self.kernel, up=self.factor, down=1, pad=self.pad)
        return out


class Downsample(nn.Module):
    def __init__(self, kernel: List[int], factor: int = 2):
        """Downsample 2D input tensor by a factor of 2 using a given kernel.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            kernel (torch.Tensor): The kernel to use for the downsample operation. If
                a tuple, it specifies the size of the kernel and will be converted to
                a square kernel. If a list of lists, it specifies the kernel directly.
            factor (int, optional): The factor by which to downsample the input.
                Default is 2.
        """
        super().__init__()

        self.factor = factor
        k = make_kernel(kernel)
        self.register_buffer("kernel", k)

        p = k.shape[0] - factor

        pad0 = (p + 1) // 2
        pad1 = p // 2

        self.pad = (pad0, pad1)

    def forward(self, x: torch.Tensor):
        """Forward pass of the downsample module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): Input tensor to be downsampled.

        Returns:
            torch.Tensor: Downsampled output tensor.
        """
        out = upfirdn2d(x, self.kernel, up=1, down=self.factor, pad=self.pad)
        return out


class Blur(nn.Module):
    def __init__(
        self, kernel: List[int], pad: Tuple[int, int], upsample_factor: int = 1
    ):
        """Blur the input tensor using a specified kernel.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            kernel (List[int]): The kernel to use for blurring.
            pad (Tuple[int, int]): The padding mode to use.
            upsample_factor (int): The factor to use when upsampling the kernel.
        """
        super().__init__()

        k = make_kernel(kernel)

        if upsample_factor > 1:
            k = k * (upsample_factor**2)

        self.register_buffer("kernel", k)

        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the blur operation to the input tensor.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): The input tensor to blur.

        Returns:
            torch.Tensor: The blurred tensor.
        """
        out = upfirdn2d(x, self.kernel, pad=self.pad)
        return out


class EqualConv2d(nn.Module):
    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        use_bias: bool = True,
    ):
        """Equalized Convolutional 2D Layer.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

         Args:
             in_channel (int): Number of input channels.
             out_channel (int): Number of output channels.
             kernel_size (int): Size of the convolutional kernel.
             stride (int): Stride value for the convolutional operation. Default is 1.
             padding (int): Padding value for the convolutional operation. Default is 0.
             use_bias (bool): Whether to include bias term. Default: True.
        """
        super().__init__()

        self.weight = nn.Parameter(
            torch.randn(out_channel, in_channel, kernel_size, kernel_size)
        )
        self.scale = 1 / math.sqrt(in_channel * kernel_size**2)

        self.stride = stride
        self.padding = padding

        self.bias: Optional[torch.Tensor] = None
        if use_bias:
            self.bias = nn.Parameter(torch.zeros(out_channel))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass through the convolutional layer.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): Input tensor to the convolutional layer.

        Returns:
            torch.Tensor: Output tensor after the convolutional operation.
        """
        out = F.conv2d(
            x,
            self.weight * self.scale,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
        )
        return out

    def __repr__(self) -> str:
        """Get a string representation of the convolutional layer.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Returns:
            str: String representation of the convolutional layer.
        """
        return (
            f"{self.__class__.__name__}({self.weight.shape[1]}, {self.weight.shape[0]},"
            f" {self.weight.shape[2]}, stride={self.stride}, padding={self.padding})"
        )


class EqualLinear(nn.Module):
    """Linear layer with equalized learning rate and optional activation function.

    Adapted from: https://github.com/omertov/encoder4editing/blob/main/
    models/stylegan2/model.py

    Args:
        in_dim (int): Input dimension.
        out_dim (int): Output dimension.
        use_bias (bool): If True, adds a learnable bias to the output.
        bias_init (float): Bias initialization value.
        lr_mul (float): Learning rate multiplier.
        activation (Optional[str]): Activation function to use. If None, no
            activation is applied.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        use_bias: bool = True,
        bias_init: float = 0.0,
        lr_mul: float = 1.0,
        activation: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.weight = nn.Parameter(torch.randn(out_dim, in_dim).div_(lr_mul))

        self.bias: Optional[torch.Tensor] = None
        if use_bias:
            self.bias = nn.Parameter(torch.zeros(out_dim).fill_(bias_init))

        self.activation = activation

        self.scale = (1 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass of EqualLinear module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        if self.activation:
            out = F.linear(x, self.weight * self.scale)
            if self.bias is not None:
                out = fused_leaky_relu(out, self.bias * self.lr_mul)
            else:
                out = fused_leaky_relu(out, self.bias)
        else:
            if self.bias is not None:
                out = F.linear(
                    x, self.weight * self.scale, bias=self.bias * self.lr_mul
                )
            else:
                out = F.linear(x, self.weight * self.scale, bias=self.bias)
        return out

    def __repr__(self) -> str:
        """Returns a string containing a printable representation of the module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Returns:
            str: A string containing a printable representation of the module.
        """
        return (
            f"{self.__class__.__name__}({self.weight.shape[1]}, "
            f"{self.weight.shape[0]})"
        )


class ScaledLeakyReLU(nn.Module):
    def __init__(self, negative_slope: float = 0.2):
        """ScaledLeakyReLU activation function.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            negative_slope (float, optional): Slope of the negative part of the
                activation function. Default is 0.2.
        """
        super().__init__()

        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the ScaledLeakyReLU activation function element-wise to the input
        tensor.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Tensor with ScaledLeakyReLU applied element-wise.
        """
        out = F.leaky_relu(x, negative_slope=self.negative_slope)
        return out * math.sqrt(2)


class ModulatedConv2d(nn.Module):
    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        kernel_size: int,
        style_dim: int,
        demodulate: bool = True,
        upsample: bool = False,
        downsample: bool = False,
        blur_kernel: Optional[List[int]] = None,
    ) -> None:
        """Modulated convolution layer used in StyleGAN2 generator.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            in_channel (int): Number of channels in the input tensor.
            out_channel (int): Number of channels produced by the convolution.
            kernel_size (int): Size of the convolving kernel.
            style_dim (int): Dimension of the style vector used to modulate the weights.
            demodulate (bool): If True, demodulate the output of the convolution.
            upsample (bool): If True, upsample the input tensor before convolution.
            downsample (bool): If True, downsample the input tensor after convolution.
            blur_kernel (List[int]): Kernel used for blurring if upsample or
                downsample is True.
        """
        super().__init__()

        if blur_kernel is None:
            blur_kernel = [1, 3, 3, 1]

        self.eps = 1e-8
        self.kernel_size = kernel_size
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.upsample = upsample
        self.downsample = downsample

        if upsample:
            factor = 2
            p = (len(blur_kernel) - factor) - (kernel_size - 1)
            pad0 = (p + 1) // 2 + factor - 1
            pad1 = p // 2 + 1

            self.blur = Blur(blur_kernel, pad=(pad0, pad1), upsample_factor=factor)

        if downsample:
            factor = 2
            p = (len(blur_kernel) - factor) + (kernel_size - 1)
            pad0 = (p + 1) // 2
            pad1 = p // 2

            self.blur = Blur(blur_kernel, pad=(pad0, pad1))

        fan_in = in_channel * kernel_size**2
        self.scale = 1 / math.sqrt(fan_in)
        self.padding = kernel_size // 2

        self.weight = nn.Parameter(
            torch.randn(1, out_channel, in_channel, kernel_size, kernel_size)
        )

        self.modulation = EqualLinear(style_dim, in_channel, bias_init=1)

        self.demodulate = demodulate

    def __repr__(self) -> str:
        """Returns a string containing a printable representation of the module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Returns:
            str: A string containing a printable representation of the module.
        """
        return (
            f"{self.__class__.__name__}({self.in_channel}, {self.out_channel}, "
            f"{self.kernel_size}, upsample={self.upsample}, "
            f"downsample={self.downsample})"
        )

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """Forward pass of the modulated convolution layer.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channel,
                height, width).
            style (torch.Tensor): Style tensor of shape (batch_size, style_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channel, height,
                width).
        """
        batch, in_channel, height, width = x.shape

        style = self.modulation(style).view(batch, 1, in_channel, 1, 1)
        weight = self.scale * self.weight * style

        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum([2, 3, 4]) + 1e-8)
            weight = weight * demod.view(batch, self.out_channel, 1, 1, 1)

        weight = weight.view(
            batch * self.out_channel, in_channel, self.kernel_size, self.kernel_size
        )

        if self.upsample:
            x = x.view(1, batch * in_channel, height, width)
            weight = weight.view(
                batch, self.out_channel, in_channel, self.kernel_size, self.kernel_size
            )
            weight = weight.transpose(1, 2).reshape(
                batch * in_channel, self.out_channel, self.kernel_size, self.kernel_size
            )
            out = F.conv_transpose2d(x, weight, padding=0, stride=2, groups=batch)
            _, _, height, width = out.shape
            out = out.view(batch, self.out_channel, height, width)
            out = self.blur(out)
        elif self.downsample:
            x = self.blur(x)
            _, _, height, width = x.shape
            x = x.view(1, batch * in_channel, height, width)
            out = F.conv2d(x, weight, padding=0, stride=2, groups=batch)
            _, _, height, width = out.shape
            out = out.view(batch, self.out_channel, height, width)
        else:
            x = x.view(1, batch * in_channel, height, width)
            out = F.conv2d(x, weight, padding=self.padding, groups=batch)
            _, _, height, width = out.shape
            out = out.view(batch, self.out_channel, height, width)
        return out


class NoiseInjection(nn.Module):
    """Applies noise to the input image."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(
        self, image: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass of the noise injection module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            image (torch.Tensor): Input image tensor.
            noise (torch.Tensor, optional): Noise tensor to add to the image. If
                not provided, a new tensor will be created. Default is None.

        Returns:
            torch.Tensor: Output tensor after adding noise to the input image.
        """
        if noise is None:
            batch, _, height, width = image.shape
            noise = image.new_empty(batch, 1, height, width).normal_()
        return image + self.weight * noise


class ConstantInput(nn.Module):
    def __init__(self, channel: int, size: int = 4):
        """A module that generates a constant input tensor with the specified number
        of channels and size.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            channel (int): The number of channels in the output tensor.
            size (int, optional): The size of the output tensor. Defaults to 4.
        """
        super().__init__()

        self.input = nn.Parameter(torch.randn(1, channel, size, size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate a constant input tensor with the specified number of channels
        and size.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: A tensor with the same batch size as input and a constant
                value.
        """
        batch = x.shape[0]
        out = self.input.repeat(batch, 1, 1, 1)
        return out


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
    ):
        """A convolutional block with modulation, noise injection, activation, and
        optionally upsampling/downsampling.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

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

        self.noise = NoiseInjection()
        self.activate = FusedLeakyReLU(out_channel)

    def forward(
        self, x: torch.Tensor, style: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass of the styled convolutional block.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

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


class ToRGB(nn.Module):
    def __init__(
        self,
        in_channel: int,
        style_dim: int,
        upsample: bool = True,
        blur_kernel: Optional[List[int]] = None,
    ):
        """To RGB (image space) from features.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            in_channel (int): Number of input channels.
            style_dim (int): Dimension of the style vector.
            upsample (bool): Whether to apply upsampling. Defaults to True.
            blur_kernel (List[int]): Blur kernel for upsampling. Default is
                [1, 3, 3, 1].
        """
        super().__init__()

        if blur_kernel is None:
            blur_kernel = [1, 3, 3, 1]

        if upsample:
            self.upsample = Upsample(blur_kernel)

        self.conv = ModulatedConv2d(in_channel, 3, 1, style_dim, demodulate=False)
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(
        self, x: torch.Tensor, style: torch.Tensor, skip: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass of ToRGB module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (Tensor): Input tensor.
            style (Tensor): Style tensor.
            skip (Optional[Tensor]): Skip tensor from the generator. Defaults to None.

        Returns:
            Tensor: RGB image(s).
        """
        out = self.conv(x, style)
        out = out + self.bias

        if skip is not None:
            skip = self.upsample(skip)

            out = out + skip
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
    ):
        """Generator module for the StyleGAN2 model.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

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
        """
        super().__init__()

        if blur_kernel is None:
            blur_kernel = [1, 3, 3, 1]

        self.size = size

        self.style_dim = style_dim

        layers: List[Any] = [PixelNorm()]

        for i in range(n_mlp):
            layers.append(
                EqualLinear(
                    style_dim, style_dim, lr_mul=lr_mlp, activation="fused_lrelu"
                )
            )

        self.style = nn.Sequential(*layers)

        self.channels = {
            4: 512,
            8: 512,
            16: 512,
            32: 512,
            64: 256 * channel_multiplier,
            128: 128 * channel_multiplier,
            256: 64 * channel_multiplier,
            512: 32 * channel_multiplier,
            1024: 16 * channel_multiplier,
        }

        self.input = ConstantInput(self.channels[4])
        self.conv1 = StyledConv(
            self.channels[4], self.channels[4], 3, style_dim, blur_kernel=blur_kernel
        )
        self.to_rgb1 = ToRGB(self.channels[4], style_dim, upsample=False)

        self.log_size = int(math.log(size, 2))
        self.num_layers = (self.log_size - 2) * 2 + 1

        self.convs = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.to_rgbs = nn.ModuleList()
        self.noises = nn.Module()

        in_channel = self.channels[4]

        for layer_idx in range(self.num_layers):
            res = (layer_idx + 5) // 2
            shape = [1, 1, 2**res, 2**res]
            self.noises.register_buffer(f"noise_{layer_idx}", torch.randn(*shape))

        for i in range(3, self.log_size + 1):
            out_channel = self.channels[2**i]

            self.convs.append(
                StyledConv(
                    in_channel,
                    out_channel,
                    3,
                    style_dim,
                    upsample=True,
                    blur_kernel=blur_kernel,
                )
            )

            self.convs.append(
                StyledConv(
                    out_channel, out_channel, 3, style_dim, blur_kernel=blur_kernel
                )
            )

            self.to_rgbs.append(ToRGB(out_channel, style_dim))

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
        return_features: bool = False,
        inject_index: Optional[int] = None,
        truncation: float = 1,
        truncation_latent: Optional[torch.Tensor] = None,
        input_is_latent: bool = False,
        noise: Optional[List[Optional[torch.Tensor]]] = None,
        randomize_noise: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass of the StyleGAN2 generator.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            styles (Union[List[torch.Tensor], torch.Tensor]): Input tensor or list of
                input tensors to the StyleGAN2 Generator. If `input_is_latent` is
                True, then `styles` should be a latent code tensor of shape
                `(batch_size, self.style_dim)`. Otherwise, it should be a list of
                style tensors of shape `(batch_size, self.style_dim)` for each image
                in the batch.
            return_latents (bool): If True, return the latent tensor `latent`.
            return_features (bool): If True, return the features tensor `out`.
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
            randomize_noise (bool): If True, generate new noise tensors. If False,
                use pre-initialized noise tensors.

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: Generated image tensor and the
                latent tensor (if `return_latents` is True).
        """
        if not input_is_latent:
            styles = [self.style(s) for s in styles]

        if noise is None:
            if randomize_noise:
                noise = [None] * self.num_layers
            else:
                noise = [
                    getattr(self.noises, f"noise_{i}") for i in range(self.num_layers)
                ]

        if truncation < 1:
            style_t = []

            for style in styles:
                style_t.append(
                    truncation_latent + truncation * (style - truncation_latent)
                )

            styles = style_t

        if len(styles) < 2:
            inject_index = self.n_latent

            if styles[0].ndim < 3:
                latent = styles[0].unsqueeze(1).repeat(1, inject_index, 1)
            else:
                latent = styles[0]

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
        elif return_features:
            return image, out
        else:
            return image, None


class ConvLayer(nn.Sequential):
    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        kernel_size: int,
        downsample: bool = False,
        blur_kernel: Optional[List[int]] = None,
        use_bias: bool = True,
        activate: bool = True,
    ):
        """Convolutional layer used in the StyleGAN2 Discriminator.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            in_channel (int): Number of input channels.
            out_channel (int): Number of output channels.
            kernel_size (int): Size of the kernel.
            downsample (bool, optional): If True, perform downsampling.
                Default is False.
            blur_kernel (List[int], optional): Kernel used for blurring during
                downsampling. Default is [1, 3, 3, 1].
            use_bias (bool, optional): If True, include bias terms in the convolutional
                layer. Default is True.
            activate (bool, optional): If True, apply activation function after
                convolution. Default is True.
        """
        if blur_kernel is None:
            blur_kernel = [1, 3, 3, 1]

        layers: List[Any] = []

        if downsample:
            factor = 2
            p = (len(blur_kernel) - factor) + (kernel_size - 1)
            pad0 = (p + 1) // 2
            pad1 = p // 2

            layers.append(Blur(blur_kernel, pad=(pad0, pad1)))

            stride = 2
            self.padding = 0

        else:
            stride = 1
            self.padding = kernel_size // 2

        layers.append(
            EqualConv2d(
                in_channel,
                out_channel,
                kernel_size,
                padding=self.padding,
                stride=stride,
                use_bias=use_bias and not activate,
            )
        )

        if activate:
            if use_bias:
                layers.append(FusedLeakyReLU(out_channel))
            else:
                layers.append(ScaledLeakyReLU(0.2))

        super().__init__(*layers)


class ResBlock(nn.Module):
    def __init__(self, in_channel: int, out_channel: int) -> None:
        """Residual block used in the generator network of StyleGAN.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            in_channel (int): Number of input channels.
            out_channel (int): Number of output channels.
        """
        super().__init__()

        self.conv1 = ConvLayer(in_channel, in_channel, 3)
        self.conv2 = ConvLayer(in_channel, out_channel, 3, downsample=True)

        self.skip = ConvLayer(
            in_channel, out_channel, 1, downsample=True, activate=False, use_bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass of the Residual block.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        out = self.conv1(x)
        out = self.conv2(out)

        skip = self.skip(x)
        out = (out + skip) / math.sqrt(2)
        return out


class Discriminator(nn.Module):
    """Discriminator network used in the StyleGAN2 architecture.

    Adapted from: https://github.com/omertov/encoder4editing/blob/main/
    models/stylegan2/model.py

    Args:
        size (int): The spatial resolution of the input image (e.g., 4, 8, 16, 32, ...).
        channel_multiplier (int, optional): Controls the number of channels in the
            intermediate layers of the network. Default is 2.
    """

    def __init__(self, size: int, channel_multiplier: int = 2) -> None:
        super().__init__()

        channels = {
            4: 512,
            8: 512,
            16: 512,
            32: 512,
            64: 256 * channel_multiplier,
            128: 128 * channel_multiplier,
            256: 64 * channel_multiplier,
            512: 32 * channel_multiplier,
            1024: 16 * channel_multiplier,
        }

        convs: List[Any] = [ConvLayer(3, channels[size], 1)]

        log_size = int(math.log(size, 2))

        in_channel = channels[size]

        for i in range(log_size, 2, -1):
            out_channel = channels[2 ** (i - 1)]

            convs.append(ResBlock(in_channel, out_channel))

            in_channel = out_channel

        self.convs = nn.Sequential(*convs)

        self.stddev_group = 4
        self.stddev_feat = 1

        self.final_conv = ConvLayer(in_channel + 1, channels[4], 3)
        self.final_linear = nn.Sequential(
            EqualLinear(channels[4] * 4 * 4, channels[4], activation="fused_lrelu"),
            EqualLinear(channels[4], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the discriminator.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/model.py

        Args:
            x (torch.Tensor): An input tensor of shape (batch_size, channels, height,
                width).

        Returns:
            torch.Tensor: A scalar representing the probability that the input image
                is real.
        """
        out = self.convs(x)

        batch, channel, height, width = out.shape
        group = min(batch, self.stddev_group)
        stddev = out.view(
            group, -1, self.stddev_feat, channel // self.stddev_feat, height, width
        )
        stddev = torch.sqrt(stddev.var(0, unbiased=False) + 1e-8)
        stddev = stddev.mean([2, 3, 4], keepdims=True).squeeze(2)
        stddev = stddev.repeat(group, 1, height, width)
        out = torch.cat([out, stddev], 1)

        out = self.final_conv(out)

        out = out.view(batch, -1)
        out = self.final_linear(out)
        return out
