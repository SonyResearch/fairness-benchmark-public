# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict
import numpy as np

from typing import Optional, List


class G_mapping(nn.Sequential):
    def __init__(self, nonlinearity="lrelu", use_wscale=True):
        act, gain = {
            "relu": (torch.relu, np.sqrt(2)),
            "lrelu": (nn.LeakyReLU(negative_slope=0.2), np.sqrt(2)),
        }[nonlinearity]
        layers = [
            ("pixel_norm", PixelNormLayer()),  # noqa: F821
            (
                "dense0",
                MyLinear(  # noqa: F821
                    512,
                    512,
                    gain=gain,  # noqa: F821
                    lrmul=0.01,
                    use_wscale=use_wscale,
                ),
            ),
            ("dense0_act", act),
            (
                "dense1",
                MyLinear(  # noqa: F821
                    512,
                    512,
                    gain=gain,  # noqa: F821
                    lrmul=0.01,
                    use_wscale=use_wscale,
                ),
            ),
            ("dense1_act", act),
            (
                "dense2",
                MyLinear(  # noqa: F821
                    512,
                    512,
                    gain=gain,  # noqa: F821
                    lrmul=0.01,
                    use_wscale=use_wscale,
                ),
            ),
            ("dense2_act", act),
            (
                "dense3",
                MyLinear(  # noqa: F821
                    512,
                    512,
                    gain=gain,  # noqa: F821
                    lrmul=0.01,
                    use_wscale=use_wscale,
                ),
            ),
            ("dense3_act", act),
            (
                "dense4",
                MyLinear(  # noqa: F821
                    512,
                    512,
                    gain=gain,  # noqa: F821
                    lrmul=0.01,
                    use_wscale=use_wscale,
                ),
            ),
            ("dense4_act", act),
            (
                "dense5",
                MyLinear(  # noqa: F821
                    512,
                    512,
                    gain=gain,  # noqa: F821
                    lrmul=0.01,
                    use_wscale=use_wscale,
                ),
            ),
            ("dense5_act", act),
            (
                "dense6",
                MyLinear(  # noqa: F821
                    512,
                    512,
                    gain=gain,  # noqa: F821
                    lrmul=0.01,
                    use_wscale=use_wscale,
                ),
            ),
            ("dense6_act", act),
            (
                "dense7",
                MyLinear(  # noqa: F821
                    512,
                    512,
                    gain=gain,  # noqa: F821
                    lrmul=0.01,
                    use_wscale=use_wscale,
                ),
            ),
            ("dense7_act", act),
        ]
        super().__init__(OrderedDict(layers))

    def forward(self, x):
        x = super().forward(x)
        return x


class EqualLinear(nn.Module):
    """Linear layer with equalized learning rate and optional activation function.

    Adapted from: https://github.com/lernapparat/lernapparat

    Args:
        input_size (int): Number of input features.
        output_size (int): Number of output features.
        gain (float, optional): Gain factor. Default is sqrt(2).
        use_wscale (bool, optional): Whether to use weight scaling. Default is False.
        lrmul (float, optional): Learning rate multiplier. Default is 1.
        bias (bool, optional): Whether to use bias. Default is True.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        gain: float = 2 ** (0.5),
        use_wscale: bool = False,
        lrmul: float = 1,
        use_bias: bool = True,
    ):
        super().__init__()
        # He init
        he_std = gain * input_size ** (-0.5)
        # Equalized learning rate and custom learning rate multiplier.
        if use_wscale:
            init_std = 1.0 / lrmul
            self.w_mul = he_std * lrmul
        else:
            init_std = he_std / lrmul
            self.w_mul = lrmul
        self.weight = torch.nn.Parameter(
            torch.randn(output_size, input_size) * init_std
        )

        self.bias: Optional[torch.Tensor] = None
        if use_bias:
            self.bias = torch.nn.Parameter(torch.zeros(output_size))
            self.b_mul = lrmul
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass of EqualLinear module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        bias = self.bias
        if bias is not None:
            bias = bias * self.b_mul
        return F.linear(x, self.weight * self.w_mul, bias)


class EqualConv2d(nn.Module):
    """Equalized Convolutional 2D Layer.

    Adapted from: https://github.com/lernapparat/lernapparat

    Args:
        input_channels (int): Number of input channels.
        output_channels (int): Number of output channels.
        kernel_size (int): Size of the convolutional kernel.
        gain (float, optional): Scaling factor for weight initialization.
            Default is sqrt(2).
        use_wscale (bool, optional): Whether to use the weight scale.
            Default is False.
        lrmul (float, optional): Learning rate multiplier. Default is 1.
        bias (bool, optional): Whether to include bias term. Default is True.
        intermediate (nn.Module, optional): Intermediate module to apply to the output.
            Default is None.
        upscale (bool, optional): Whether to perform upscaling. Default is False.
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        gain: float = 2**0.5,
        use_wscale: bool = False,
        lrmul: float = 1,
        use_bias: bool = True,
        intermediate: Optional[nn.Module] = None,
        upscale: bool = False,
    ) -> None:
        super().__init__()

        self.upscale: Optional[nn.Module] = None
        if upscale:
            self.upscale = Upscale2d()
        else:
            self.upscale = None

        # He init
        he_std = gain * (input_channels * kernel_size**2) ** (-0.5)
        self.kernel_size = kernel_size
        if use_wscale:
            init_std = 1.0 / lrmul
            self.w_mul = he_std * lrmul
        else:
            init_std = he_std / lrmul
            self.w_mul = lrmul
        self.weight = torch.nn.Parameter(
            torch.randn(output_channels, input_channels, kernel_size, kernel_size)
            * init_std
        )

        self.bias: Optional[torch.Tensor] = None
        if use_bias:
            self.bias = torch.nn.Parameter(torch.zeros(output_channels))
            self.b_mul = lrmul
        else:
            self.bias = None
        self.intermediate = intermediate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass of EqualConv2d module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        bias = self.bias
        if bias is not None:
            bias = bias * self.b_mul

        have_convolution = False
        if self.upscale is not None and min(x.shape[2:]) * 2 >= 128:
            # Fused upscale + conv from StyleGAN
            w = self.weight * self.w_mul
            w = w.permute(1, 0, 2, 3)

            # Not efficient.
            w = F.pad(w, (1, 1, 1, 1))
            w = (
                w[:, :, 1:, 1:]
                + w[:, :, :-1, 1:]
                + w[:, :, 1:, :-1]
                + w[:, :, :-1, :-1]
            )
            x = F.conv_transpose2d(x, w, stride=2, padding=int((w.size(-1) - 1) // 2))
            have_convolution = True
        elif self.upscale is not None:
            x = self.upscale(x)

        if not have_convolution and self.intermediate is None:
            return F.conv2d(
                x, self.weight * self.w_mul, bias, padding=int(self.kernel_size // 2)
            )
        elif not have_convolution:
            x = F.conv2d(
                x, self.weight * self.w_mul, None, padding=int(self.kernel_size // 2)
            )

        if self.intermediate is not None:
            x = x
            x = self.intermediate(x)
        if bias is not None:
            x = x + bias.view(1, -1, 1, 1)
        return x


class NoiseInjection(nn.Module):
    """Adds per-pixel noise with per-channel weight to the input tensor.

    Adapted from: https://github.com/lernapparat/lernapparat

    Args:
        channels (int): Number of channels in the input tensor.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels))
        self.noise = None

    def forward(
        self, x: torch.Tensor, noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Perform forward pass of NoiseInjection module.

        Args:
            x (torch.Tensor): Input tensor of shape (N, C, H, W).
            noise (torch.Tensor, optional): Predefined noise tensor of shape
                (N, 1, H, W). Default is None.

        Returns:
            torch.Tensor: Output tensor with noise added.
        """
        if noise is None and self.noise is None:
            noise = torch.randn(
                x.size(0), 1, x.size(2), x.size(3), device=x.device, dtype=x.dtype
            )
        elif noise is None:
            noise = self.noise
        x = x + self.weight.view(1, -1, 1, 1) * noise
        return x


class StyleMod(nn.Module):
    """Applies style modulation on input tensor using the given latent vector.

    Adapted from: https://github.com/lernapparat/lernapparat

    Args:
        latent_size (int): size of the latent vector.
        channels (int): number of channels in the input tensor.
        use_wscale (bool): whether to use equalized learning rate.
    """

    def __init__(self, latent_size: int, channels: int, use_wscale: bool) -> None:
        super(StyleMod, self).__init__()
        self.lin = EqualLinear(
            latent_size, channels * 2, gain=1.0, use_wscale=use_wscale
        )

    def forward(self, x: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """Perform forward pass of StyleMod module.

        Args:
            x (torch.Tensor): Input tensor of shape (N, C, H, W).
            latent (torch.Tensor): Tensor of shape (N, latent_size).

        Returns:
            torch.Tensor: Output tensor of shape (N, C, H, W).
        """
        # style is [batch_size, n_channels*2]
        style = self.lin(latent)
        shape = [-1, 2, x.size(1)] + (x.dim() - 2) * [1]
        # [batch_size, 2, n_channels, ...]
        style = style.view(shape)
        x = x * (style[:, 0] + 1.0) + style[:, 1]
        return x


class PixelNorm(nn.Module):
    """Pixel-wise normalization module.

    Adapted from: https://github.com/lernapparat/lernapparat

    Args:
        epsilon (float): A small value added to the denominator for numerical
            stability. Default is 1e-8.
    """

    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass of PixelNorm module.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_channels,
                height, width).

        Returns:
            torch.Tensor: Normalized output tensor of the same shape as the input
                tensor.
        """
        return x * torch.rsqrt(torch.mean(x**2, dim=1, keepdim=True) + self.epsilon)


class Blur(nn.Module):
    """Blur module that performs a 2D convolution with a Gaussian kernel.

    Adapted from: https://github.com/lernapparat/lernapparat

    Args:
        kernel (Optional[List[int]]): The weights of the kernel to convolve with.
            Default is [1, 2, 1].
        normalize (bool): Whether to normalize the kernel. Default is True.
        flip (bool): Whether to flip the kernel. Default is False.
        stride (int): The stride of the convolution. Default is 1.
    """

    def __init__(
        self,
        kernel: Optional[List[int]] = None,
        normalize: bool = True,
        flip: bool = False,
        stride: int = 1,
    ) -> None:
        super(Blur, self).__init__()

        if kernel is None:
            kernel = [1, 2, 1]

        k = torch.tensor(kernel, dtype=torch.float32)
        k = k[:, None] * k[None, :]
        k = k[None, None]
        if normalize:
            k = k / k.sum()
        if flip:
            k = k[:, :, ::-1, ::-1]
        self.register_buffer("kernel", k)

        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a Gaussian blur to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_channels,
                height, width).

        Returns:
            torch.Tensor: Blurred output tensor of the same shape as the input tensor.
        """
        # Prevent mypy from throwing an error that self.kernel is not callable when
        # trying to expand it or access its size.
        kernel = (
            self.kernel.clone().detach().requires_grad_(True)
        )  # torch.tensor(self.kernel, device='cuda')

        expanded_kernel = kernel.expand(x.size(1), -1, -1, -1)
        x = F.conv2d(
            x,
            expanded_kernel,
            stride=self.stride,
            padding=int((kernel.size(2) - 1) / 2),
            groups=x.size(1),
        )
        return x


def upscale2d(x: torch.Tensor, factor: int = 2, gain: float = 1) -> torch.Tensor:
    """Upscales an input tensor by a factor using nearest-neighbor upsampling and
    a gain factor.

    Adapted from: https://github.com/lernapparat/lernapparat

    Args:
        x (torch.Tensor): Input tensor of shape (batch_size, num_channels,
            height, width).
        factor (int): Factor by which to upscale the input tensor. Default is 2.
        gain (float): Gain factor to apply to the input tensor. Default is 1.

    Returns:
        torch.Tensor: Upscaled output tensor of shape (batch_size, num_channels,
            factor * height, factor * width).

    Raises:
        ValueError: If input tensor does not have 4 dimensions.
    """
    if x.dim() != 4:
        raise ValueError(
            f"Input tensor must have 4 dimensions, but got " f"{x.dim()} dimensions."
        )
    if gain != 1:
        x = x * gain
    if factor != 1:
        shape = x.shape
        x = x.view(shape[0], shape[1], shape[2], 1, shape[3], 1).expand(
            -1, -1, -1, factor, -1, factor
        )
        x = x.contiguous().view(
            shape[0], shape[1], factor * shape[2], factor * shape[3]
        )
    return x


class Upscale2d(nn.Module):
    def __init__(self, factor: int = 2, gain: float = 1):
        """Module that upscales an input tensor by a factor of  using nearest-neighbor
        upsampling and a gain factor.

        Adapted from: https://github.com/lernapparat/lernapparat

        Args:
            factor (int): The factor by which to upscale the input tensor. Default is 2.
            gain (float): The gain factor to apply to the input tensor. Default is 1.

        Raises:
            ValueError: If factor is not an integer greater than or equal to 1.
        """
        super().__init__()
        if not isinstance(factor, int) or factor < 1:
            raise ValueError("`factor` must be an integer greater than or equal to 1.")

        self.gain = gain
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upscale the input tensor by a factor using nearest-neighbor upsampling
        and a gain factor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_channels,
                height, width).

        Returns:
            torch.Tensor: Upscaled output tensor of shape (batch_size, num_channels,
                factor * height, factor * width).
        """
        return upscale2d(x, factor=self.factor, gain=self.gain)


class GeneratorMapping(nn.Sequential):
    """Mapping network used in the generator of a StyleGAN.

    Adapted from: https://github.com/lernapparat/lernapparat

    Args:
        nonlinearity (str): The type of nonlinearity to use. Options: "relu" or
            "lrelu". Default is "lrelu".
        use_wscale (bool): Whether to use equalized learning rate. Default is True.
    """

    def __init__(self, nonlinearity: str = "lrelu", use_wscale: bool = True) -> None:
        act: nn.Module
        if nonlinearity == "lrelu":
            act = nn.LeakyReLU(negative_slope=0.2)
        elif nonlinearity == "relu":
            act = nn.ReLU()
        else:
            raise NotImplementedError(f"{nonlinearity} is not implemented.")

        gain = np.sqrt(2)

        layers_list = [
            ("pixel_norm", PixelNorm()),
            (
                "dense0",
                EqualLinear(512, 512, gain=gain, lrmul=0.01, use_wscale=use_wscale),
            ),
            ("dense0_act", act),
            (
                "dense1",
                EqualLinear(512, 512, gain=gain, lrmul=0.01, use_wscale=use_wscale),
            ),
            ("dense1_act", act),
            (
                "dense2",
                EqualLinear(512, 512, gain=gain, lrmul=0.01, use_wscale=use_wscale),
            ),
            ("dense2_act", act),
            (
                "dense3",
                EqualLinear(512, 512, gain=gain, lrmul=0.01, use_wscale=use_wscale),
            ),
            ("dense3_act", act),
            (
                "dense4",
                EqualLinear(512, 512, gain=gain, lrmul=0.01, use_wscale=use_wscale),
            ),
            ("dense4_act", act),
            (
                "dense5",
                EqualLinear(512, 512, gain=gain, lrmul=0.01, use_wscale=use_wscale),
            ),
            ("dense5_act", act),
            (
                "dense6",
                EqualLinear(512, 512, gain=gain, lrmul=0.01, use_wscale=use_wscale),
            ),
            ("dense6_act", act),
            (
                "dense7",
                EqualLinear(512, 512, gain=gain, lrmul=0.01, use_wscale=use_wscale),
            ),
            ("dense7_act", act),
        ]
        layers = OrderedDict([(name, module) for name, module in layers_list])
        super().__init__(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the mapping network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 512).
        """
        x = super().forward(x)
        return x


class Epilogue(nn.Module):
    def __init__(
        self,
        channels: int,
        dlatent_size: int,
        use_wscale: bool,
        use_noise: bool,
        use_pixel_norm: bool,
        use_instance_norm: bool,
        use_styles: bool,
        activation_layer: nn.Module,
    ):
        """Things to do at the end of each layer.

        Adapted from: https://github.com/lernapparat/lernapparat

        Args:
            channels (int): Number of output channels.
            dlatent_size (int): Dimensionality of the disentangled latent space (W).
            use_wscale (bool): Whether to use the scale of weight initializer.
            use_noise (bool): Whether to use noise injection.
            use_pixel_norm (bool): Whether to use pixelwise normalization.
            use_instance_norm (bool): Whether to use instance normalization.
            use_styles (bool): Whether to use style modulation.
            activation_layer (nn.Module): Activation function to use.
        """
        super().__init__()
        layers = []

        self.noise: Optional[NoiseInjection] = None
        if use_noise:
            self.noise = NoiseInjection(channels)

        layers.append(("activation", activation_layer))
        if use_pixel_norm:
            layers.append(("pixel_norm", PixelNorm()))
        if use_instance_norm:
            layers.append(("instance_norm", nn.InstanceNorm2d(channels)))

        self.top_epi = nn.Sequential(OrderedDict(layers))

        self.style_mod: Optional[StyleMod] = None
        if use_styles:
            self.style_mod = StyleMod(dlatent_size, channels, use_wscale=use_wscale)

    def forward(
        self,
        x: torch.Tensor,
        dlatents_in_slice: Optional[torch.Tensor] = None,
        noise_in_slice: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass of the Epilogue module.

        Args:
            x (torch.Tensor): Input tensor of shape (N, C, H, W).
            dlatents_in_slice (Optional[torch.Tensor]): Disentangled latents of shape
                (N, dlatent_size).
            noise_in_slice (Optional[torch.Tensor]): Noise tensor of shape (N, 1, H, W).

        Returns:
            torch.Tensor: Output tensor of shape (N, C, H, W).
        """
        if self.noise is not None:
            x = self.noise(x, noise=noise_in_slice)
        x = self.top_epi(x)
        if self.style_mod is not None:
            x = self.style_mod(x, dlatents_in_slice)
        else:
            assert dlatents_in_slice is None
        return x


class InputBlock(nn.Module):
    def __init__(
        self,
        nf: int,
        dlatent_size: int,
        const_input_layer: bool,
        gain: float,
        use_wscale: bool,
        use_noise: bool,
        use_pixel_norm: bool,
        use_instance_norm: bool,
        use_styles: bool,
        activation_layer: nn.Module,
    ) -> None:
        """InputBlock constructor.

        Adapted from: https://github.com/lernapparat/lernapparat

        Args:
            nf (int): Number of filters.
            dlatent_size (int): Dimensionality of the disentangled latent.
            const_input_layer (bool): Whether to use a constant input layer.
            gain (float): The slope of the linear activation function used in
                EqualConv2d and EqualLinear layers.
            use_wscale (bool): Whether to use the scale of weights.
            use_noise (bool): Whether to use noise.
            use_pixel_norm (bool): Whether to use pixel normalization.
            use_instance_norm (bool): Whether to use instance normalization.
            use_styles (bool): Whether to use style inputs.
            activation_layer (nn.Module): The activation function to be used.
        """
        super().__init__()
        self.const_input_layer = const_input_layer
        self.nf = nf
        if self.const_input_layer:
            self.const = nn.Parameter(torch.ones(1, nf, 4, 4))
            self.bias = nn.Parameter(torch.ones(nf))
        else:
            self.dense = EqualLinear(
                dlatent_size, nf * 16, gain=gain / 4, use_wscale=use_wscale
            )
        self.epi1 = Epilogue(
            nf,
            dlatent_size,
            use_wscale,
            use_noise,
            use_pixel_norm,
            use_instance_norm,
            use_styles,
            activation_layer,
        )
        self.conv = EqualConv2d(nf, nf, 3, gain=gain, use_wscale=use_wscale)
        self.epi2 = Epilogue(
            nf,
            dlatent_size,
            use_wscale,
            use_noise,
            use_pixel_norm,
            use_instance_norm,
            use_styles,
            activation_layer,
        )

    def forward(
        self, dlatents_in_range: torch.Tensor, noise_in_range: List[torch.Tensor]
    ) -> torch.Tensor:
        """Forward pass of the InputBlock.

        Args:
            dlatents_in_range (torch.Tensor): The disentangled latents for each range.
            noise_in_range (List[torch.Tensor]): The noise tensors for each range.

        Returns:
            torch.Tensor: The output tensor.
        """
        batch_size = dlatents_in_range.size(0)
        if self.const_input_layer:
            x = self.const.expand(batch_size, -1, -1, -1)
            x = x + self.bias.view(1, -1, 1, 1)
        else:
            x = self.dense(dlatents_in_range[:, 0]).view(batch_size, self.nf, 4, 4)
        x = self.epi1(x, dlatents_in_range[:, 0], noise_in_range[0])
        x = self.conv(x)
        x = self.epi2(x, dlatents_in_range[:, 1], noise_in_range[1])
        return x


class GeneratorSynthesisBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        blur_filter: Optional[List[int]],
        dlatent_size: int,
        gain: float,
        use_wscale: bool,
        use_noise: bool,
        use_pixel_norm: bool,
        use_instance_norm: bool,
        use_styles: bool,
        activation_layer: nn.Module,
    ) -> None:
        """A synthesis block in the generator network.

        Adapted from: https://github.com/lernapparat/lernapparat

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            blur_filter (Optional[List[int]]): The weights of the kernel to convolve
                with.
            dlatent_size (int): Dimensionality of the disentangled latent space (W).
            gain (float): Scaling factor for weights in convolutional layers.
            use_wscale (bool): Whether to use weight scaling.
            use_noise (bool): Whether to add Gaussian noise after each convolutional
                layer.
            use_pixel_norm (bool): Whether to use pixel normalization.
            use_instance_norm (bool): Whether to use instance normalization.
            use_styles (bool): Whether to use adaptive instance normalization.
            activation_layer (nn.Module): The activation function to be used after
                each convolutional layer.
        """
        super().__init__()
        if blur_filter:
            blur = Blur(blur_filter)
        else:
            blur = None
        self.conv0_up = EqualConv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            gain=gain,
            use_wscale=use_wscale,
            intermediate=blur,
            upscale=True,
        )
        self.epi1 = Epilogue(
            out_channels,
            dlatent_size,
            use_wscale,
            use_noise,
            use_pixel_norm,
            use_instance_norm,
            use_styles,
            activation_layer,
        )
        self.conv1 = EqualConv2d(
            out_channels, out_channels, kernel_size=3, gain=gain, use_wscale=use_wscale
        )
        self.epi2 = Epilogue(
            out_channels,
            dlatent_size,
            use_wscale,
            use_noise,
            use_pixel_norm,
            use_instance_norm,
            use_styles,
            activation_layer,
        )

    def forward(
        self,
        x: torch.Tensor,
        dlatents_in_range: torch.Tensor,
        noise_in_range: List[torch.Tensor],
    ) -> torch.Tensor:
        """Performs the forward pass of the generator synthesis block.

        Adapted from: https://github.com/lernapparat/lernapparat

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels,
                height, width).
            dlatents_in_range (torch.Tensor): Tensor of disentangled latents of shape
                (batch_size, 2, dlatent_size).
            noise_in_range (List[torch.Tensor]): A list of two noise tensors to be
                injected into the output tensor.

        Returns:
            torch.Tensor: The output tensor of the synthesis block, of shape
                (batch_size, out_channels, height*2, width*2).
        """
        x = x.cuda()
        x = self.conv0_up(x)
        x = self.epi1(x, dlatents_in_range[:, 0], noise_in_range[0])
        x = self.conv1(x)
        x = self.epi2(x, dlatents_in_range[:, 1], noise_in_range[1])
        return x


class GeneratorSynthesis(nn.Module):
    """Generator network for StyleGAN2.

    Adapted from: https://github.com/lernapparat/lernapparat

    Args:
        dlatent_size (int): Disentangled latent (W) dimensionality.
        num_channels (int): Number of output color channels.
        resolution (int): Output resolution.
        fmap_base (int): Overall multiplier for the number of feature maps.
        fmap_decay (float): log2 feature map reduction when doubling the resolution.
        fmap_max (int): Maximum number of feature maps in any layer.
        use_styles (bool): Enable style inputs?
        const_input_layer (bool): First layer is a learned constant?
        use_noise (bool): Enable noise inputs?
        nonlinearity (str): Activation function: 'relu', 'lrelu'.
        use_wscale (bool): If True enable equalized learning rate.
        use_pixel_norm (bool): Enable pixelwise feature vector normalization?
        use_instance_norm (bool): Enable instance normalization?
        blur_filter (Optional[List[int]]): The weights of the kernel to convolve with.
            If None, no filtering.
    """

    def __init__(
        self,
        dlatent_size: int = 512,
        num_channels: int = 3,
        resolution: int = 1024,
        fmap_base: int = 8192,
        fmap_decay: float = 1.0,
        fmap_max: int = 512,
        use_styles: bool = True,
        const_input_layer: bool = True,
        use_noise: bool = True,
        nonlinearity: str = "lrelu",
        use_wscale: bool = True,
        use_pixel_norm: bool = False,
        use_instance_norm: bool = True,
        blur_filter: Optional[List[int]] = None,
    ):
        super().__init__()

        if blur_filter is None:
            blur_filter = [1, 2, 1]

        def nf(stage):
            return min(int(fmap_base / (2.0 ** (stage * fmap_decay))), fmap_max)

        self.dlatent_size = dlatent_size
        resolution_log2 = int(np.log2(resolution))
        assert resolution == 2**resolution_log2 and resolution >= 4

        act: nn.Module
        if nonlinearity == "lrelu":
            act = nn.LeakyReLU(negative_slope=0.2)
        elif nonlinearity == "relu":
            act = nn.ReLU()
        else:
            raise NotImplementedError(f"{nonlinearity} is not implemented.")

        gain = np.sqrt(2)

        channels, last_channels = None, None
        blocks = []
        for res in range(2, resolution_log2 + 1):
            channels = nf(res - 1)
            name = "{s}x{s}".format(s=2**res)
            if res == 2:
                blocks.append(
                    (
                        name,
                        InputBlock(
                            channels,
                            dlatent_size,
                            const_input_layer,
                            gain,
                            use_wscale,
                            use_noise,
                            use_pixel_norm,
                            use_instance_norm,
                            use_styles,
                            act,
                        ),
                    )
                )

            else:
                if last_channels is None:
                    raise ValueError("last_channels must be an int.")
                blocks.append(
                    (
                        name,
                        GeneratorSynthesisBlock(
                            last_channels,
                            channels,
                            blur_filter,
                            dlatent_size,
                            gain,
                            use_wscale,
                            use_noise,
                            use_pixel_norm,
                            use_instance_norm,
                            use_styles,
                            act,
                        ),
                    )
                )
            last_channels = channels

        if channels is None:
            raise ValueError("channels must be an int.")

        self.torgb = EqualConv2d(
            channels, num_channels, 1, gain=1, use_wscale=use_wscale
        )
        self.blocks = nn.ModuleDict(OrderedDict(blocks))

    def forward(
        self, dlatents_in: torch.Tensor, noise_in: List[torch.Tensor]
    ) -> torch.Tensor:
        """Forward pass of the generator network.
        Args:
            dlatents_in (torch.Tensor): Disentangled latents (W) of shape
                (batch_size, num_layers, dlatent_size).
            noise_in (List[torch.Tensor]): Noise inputs as a list of tensors.
                The shape of each tensor in the list should be (batch_size,
                channels, height, width).

        Returns:
            torch.Tensor: RGB image of shape (minibatch, num_channels,
                resolution, resolution).
        """
        dlatents_in.size(0)
        x = None
        for i, block in enumerate(self.blocks.values()):
            if i == 0:
                x = block(
                    dlatents_in[:, 2 * i : 2 * i + 2], noise_in[2 * i : 2 * i + 2]
                )
            else:
                x = block(
                    x, dlatents_in[:, 2 * i : 2 * i + 2], noise_in[2 * i : 2 * i + 2]
                )
        rgb = self.torgb(x)
        return rgb
