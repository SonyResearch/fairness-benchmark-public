# ©2024 Sony AI America, Inc.
# All rights reserved.

from argparse import Namespace
import math
import numpy as np
import torch
from torch import nn
from torch.nn import Conv2d, BatchNorm2d, PReLU, Sequential, Module
import torch.nn.functional as F

from utility_evaluation.tasks.face_encoding.utils.irse import (
    get_blocks,
    bottleneck_IR,
    bottleneck_IR_SE,
)
from utility_evaluation.tasks.face_encoding.utils.stylegan2.model import EqualLinear

from typing import Type, Union


def _upsample_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Upsample and add two feature maps.

    Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/
    encoders/encoders.py

    Args:
        x: (torch.Tensor) Top feature map to be upsampled.
        y: (torch.Tensor) Lateral feature map.

    Returns:
        (torch.Tensor) Added feature map.

    Note:
        In PyTorch, when input size is odd, the upsampled feature map with
        `F.interpolate(..., scale_factor=2, mode='nearest')` maybe not equal to the
        lateral feature map size. E.g. original input size: [N,_,15,15] -> conv2d
        feature map size: [N,_,8,8] -> upsampled feature map size: [N,_,16,16]
        So we choose bilinear upsample which supports arbitrary output sizes.
    """
    _, _, height, width = y.size()
    return (
        F.interpolate(x, size=(height, width), mode="bilinear", align_corners=True) + y
    )


class GradualStyleBlock(Module):
    def __init__(self, in_c: int, out_c: int, spatial: int):
        """Implements a gradual style block.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/
        encoders/encoders.py

        Args:
            in_c (int): Number of input channels.
            out_c (int): Number of output channels.
            spatial (int): Spatial size of input tensor.
        """
        super(GradualStyleBlock, self).__init__()
        self.out_c = out_c
        self.spatial = spatial
        num_pools = int(np.log2(spatial))
        modules = []
        modules += [
            Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(),
        ]
        for i in range(num_pools - 1):
            modules += [
                Conv2d(out_c, out_c, kernel_size=3, stride=2, padding=1),
                nn.LeakyReLU(),
            ]
        self.convs = nn.Sequential(*modules)
        self.linear = EqualLinear(out_c, out_c, lr_mul=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies forward pass of gradual style block.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/
        encoders/encoders.py

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        x = self.convs(x)
        x = x.view(-1, self.out_c)
        x = self.linear(x)
        return x


class GradualStyleEncoder(Module):
    def __init__(self, opts: Namespace, num_layers: int, mode: str = "ir"):
        """Gradual Style Encoder module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/
        encoders/encoders.py

        Args:
            opts (Namespace): Object containing the command line arguments.
            num_layers (int): Number of layers. Should be 50, 100, or 152.
            mode (str): Mode of operation. Should be 'ir' or 'ir_se'.

        Raises:
            ValueError: If `num_layers` is not 50, 100, or 152 or `mode` is
            not 'ir' or 'ir_se'.
        """
        super(GradualStyleEncoder, self).__init__()
        if num_layers not in [50, 100, 152]:
            raise ValueError("num_layers should be 50, 100, or 152")

        blocks = get_blocks(num_layers)

        unit_module: Union[Type[bottleneck_IR], Type[bottleneck_IR_SE]]
        if mode == "ir":
            unit_module = bottleneck_IR
        elif mode == "ir_se":
            unit_module = bottleneck_IR_SE
        else:
            raise ValueError("mode should be 'ir' or 'ir_se'")

        self.input_layer = Sequential(
            Conv2d(3, 64, (3, 3), 1, 1, bias=False), BatchNorm2d(64), PReLU(64)
        )

        modules = []
        for block in blocks:
            for bottleneck in block:
                modules.append(
                    unit_module(
                        bottleneck.in_channel, bottleneck.depth, bottleneck.stride
                    )
                )
        self.body = Sequential(*modules)

        self.styles = nn.ModuleList()
        log_size = int(math.log(opts.stylegan_size, 2))
        self.style_count = 2 * log_size - 2
        self.coarse_ind = 3
        self.middle_ind = 7
        for i in range(self.style_count):
            if i < self.coarse_ind:
                style = GradualStyleBlock(512, 512, 16)
            elif i < self.middle_ind:
                style = GradualStyleBlock(512, 512, 32)
            else:
                style = GradualStyleBlock(512, 512, 64)
            self.styles.append(style)
        self.latlayer1 = nn.Conv2d(256, 512, kernel_size=1, stride=1, padding=0)
        self.latlayer2 = nn.Conv2d(128, 512, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of Gradual Style Encoder module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/
        encoders/encoders.py

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor with stacked latents.

        Raises:
            AssertionError: If c1, c2, or c3 are not found in the GradualStyleEncoder.
        """
        x = self.input_layer(x)

        latents = []
        body_modules = list(self.body._modules.values())
        c1, c2, c3 = None, None, None
        for i, body_module in enumerate(body_modules):
            x = body_module(x)
            if i == 6:
                c1 = x
            elif i == 20:
                c2 = x
            elif i == 23:
                c3 = x

        if c1 is None or c2 is None or c3 is None:
            raise ValueError(
                "Could not find c1, c2, or c3 in GradualStyleEncoder " "encoder."
            )

        for j in range(self.coarse_ind):
            latents.append(self.styles[j](c3))

        p2 = _upsample_add(c3, self.latlayer1(c2))
        for j in range(self.coarse_ind, self.middle_ind):
            latents.append(self.styles[j](p2))

        p1 = _upsample_add(p2, self.latlayer2(c1))
        for j in range(self.middle_ind, self.style_count):
            latents.append(self.styles[j](p1))

        out = torch.stack(latents, dim=1)
        return out


class Encoder4Editing(Module):
    def __init__(self, opts: Namespace, num_layers: int, mode: str = "ir") -> None:
        """Encoder for face editing. Based on the ArcFace model. The architecture is
        composed of a body and a style extraction network.

        Args:
            opts (Namespace): Object containing the command line arguments.
            num_layers (int): Number of layers in the ArcFace network. Must be one of
                [50, 100, 152].
            mode (str, optional): Architecture mode. Must be one of ['ir', 'ir_se'].
                Defaults to 'ir'.

        Raises:
            ValueError: if num_layers is not 50, 100, or 152, or if mode is not 'ir'
                or 'ir_se'.
        """
        super(Encoder4Editing, self).__init__()
        if num_layers not in [50, 100, 152]:
            raise ValueError("num_layers should be 50, 100, or 152")

        blocks = get_blocks(num_layers)

        unit_module: Union[Type[bottleneck_IR], Type[bottleneck_IR_SE]]
        if mode == "ir":
            unit_module = bottleneck_IR
        elif mode == "ir_se":
            unit_module = bottleneck_IR_SE
        else:
            raise ValueError("mode should be 'ir' or 'ir_se'")

        self.input_layer = Sequential(
            Conv2d(3, 64, (3, 3), 1, 1, bias=False), BatchNorm2d(64), PReLU(64)
        )

        modules = []
        for block in blocks:
            for bottleneck in block:
                modules.append(
                    unit_module(
                        bottleneck.in_channel, bottleneck.depth, bottleneck.stride
                    )
                )
        self.body = Sequential(*modules)

        self.styles = nn.ModuleList()
        log_size = int(math.log(opts.stylegan_size, 2))
        self.style_count = 2 * log_size - 2
        self.coarse_ind = 3
        self.middle_ind = 7

        for i in range(self.style_count):
            if i < self.coarse_ind:
                style = GradualStyleBlock(512, 512, 16)
            elif i < self.middle_ind:
                style = GradualStyleBlock(512, 512, 32)
            else:
                style = GradualStyleBlock(512, 512, 64)
            self.styles.append(style)

        self.latlayer1 = nn.Conv2d(256, 512, kernel_size=1, stride=1, padding=0)
        self.latlayer2 = nn.Conv2d(128, 512, kernel_size=1, stride=1, padding=0)

        # This corresponds to the inference stage.
        self.progressive_stage = 18

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of Encoder4Editing module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/
        encoders/encoders.py

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor with stacked latents.

        Raises:
            AssertionError: If c1, c2, or c3 are not found in the Encoder4Editing.
        """
        x = self.input_layer(x)

        body_modules = list(self.body._modules.values())
        c1, c2, c3 = None, None, None
        for i, body_module in enumerate(body_modules):
            x = body_module(x)
            if i == 6:
                c1 = x
            elif i == 20:
                c2 = x
            elif i == 23:
                c3 = x

        if c1 is None or c2 is None or c3 is None:
            raise ValueError(
                "Could not find c1, c2, or c3 in Encoder4Editing " "module."
            )

        # Infer main W and duplicate it
        w0 = self.styles[0](c3)
        w = w0.repeat(self.style_count, 1, 1).permute(1, 0, 2)
        stage = self.progressive_stage
        features = c3
        p2 = None

        # Infer additional deltas
        for i in range(1, min(stage + 1, self.style_count)):
            if i == self.coarse_ind:
                # FPN's middle features
                p2 = _upsample_add(c3, self.latlayer1(c2))
                features = p2
            elif i == self.middle_ind:
                # FPN's fine features
                if p2 is None:
                    raise ValueError("There is nothing to upsample as p2 is None.")
                p1 = _upsample_add(p2, self.latlayer2(c1))
                features = p1
            delta_i = self.styles[i](features)
            w[:, i] += delta_i
        return w


class BackboneEncoder(Module):
    def __init__(self, opts: Namespace, num_layers: int, mode: str = "ir"):
        """BackboneEncoder module from ReStyle designed for human faces.

        A  simpler backbone architecture where all style vectors are extracted from
        the final 16x16 feature map of the encoder. This module uses a simplified
        architecture with a ResNet IRSE-50 backbone.

        Adapted from: https://github.com/yuval-alaluf/restyle-encoder/blob/main/
        models/encoders/restyle_psp_encoders.py

        Args:
            opts (Namespace): Object containing the command line arguments.
            num_layers (int): Number of layers. Should be 50, 100, or 152.
            mode (str): Mode of operation. Should be 'ir' or 'ir_se'.

        Raises:
            ValueError: If `num_layers` is not 50, 100, or 152 or `mode` is
            not 'ir' or 'ir_se'.
        """
        super(BackboneEncoder, self).__init__()
        if num_layers not in [50, 100, 152]:
            raise ValueError("num_layers should be 50, 100, or 152")

        blocks = get_blocks(num_layers)

        unit_module: Union[Type[bottleneck_IR], Type[bottleneck_IR_SE]]
        if mode == "ir":
            unit_module = bottleneck_IR
        elif mode == "ir_se":
            unit_module = bottleneck_IR_SE
        else:
            raise ValueError("mode should be 'ir' or 'ir_se'")

        self.input_layer = Sequential(
            Conv2d(opts.input_nc, 64, (3, 3), 1, 1, bias=False),
            BatchNorm2d(64),
            PReLU(64),
        )
        modules = []
        for block in blocks:
            for bottleneck in block:
                modules.append(
                    unit_module(
                        bottleneck.in_channel, bottleneck.depth, bottleneck.stride
                    )
                )
        self.body = Sequential(*modules)

        self.styles = nn.ModuleList()
        log_size = int(math.log(opts.stylegan_size, 2))
        self.style_count = 2 * log_size - 2
        for i in range(self.style_count):
            style = GradualStyleBlock(512, 512, 16)
            self.styles.append(style)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the BackboneEncoder.

        Extracts the style vectors from the final 16x16 feature map of the encoder.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height,
                width).

        Returns:
            torch.Tensor: Tensor of shape (batch_size, style_count, channels, 16, 16)
                containing the style vectors extracted from the final 16x16 feature map
                of the encoder.
        """
        x = self.input_layer(x)
        x = self.body(x)
        latents = []
        for j in range(self.style_count):
            latents.append(self.styles[j](x))
        out = torch.stack(latents, dim=1)
        return out


class ProgressiveBackboneEncoder(Module):
    def __init__(self, opts: Namespace, num_layers: int, mode: str = "ir"):
        """ProgressiveBackboneEncoder module from ReStyle designed for human faces.

        A  simpler backbone architecture where all style vectors are extracted from
        the final 16x16 feature map of the encoder. This module uses a simplified
        architecture with a ResNet IRSE-50 backbone.

        Adapted from: https://github.com/yuval-alaluf/restyle-encoder/blob/main/
        models/encoders/restyle_psp_encoders.py

        Args:
            opts (Namespace): Object containing the command line arguments.
            num_layers (int): Number of layers. Should be 50, 100, or 152.
            mode (str): Mode of operation. Should be 'ir' or 'ir_se'.

        Raises:
            ValueError: If `num_layers` is not 50, 100, or 152 or `mode` is
            not 'ir' or 'ir_se'.
        """
        super(ProgressiveBackboneEncoder, self).__init__()
        if num_layers not in [50, 100, 152]:
            raise ValueError("num_layers should be 50, 100, or 152")

        blocks = get_blocks(num_layers)

        unit_module: Union[Type[bottleneck_IR], Type[bottleneck_IR_SE]]
        if mode == "ir":
            unit_module = bottleneck_IR
        elif mode == "ir_se":
            unit_module = bottleneck_IR_SE
        else:
            raise ValueError("mode should be 'ir' or 'ir_se'")

        self.input_layer = Sequential(
            Conv2d(opts.input_nc, 64, (3, 3), 1, 1, bias=False),
            BatchNorm2d(64),
            PReLU(64),
        )
        modules = []
        for block in blocks:
            for bottleneck in block:
                modules.append(
                    unit_module(
                        bottleneck.in_channel, bottleneck.depth, bottleneck.stride
                    )
                )
        self.body = Sequential(*modules)

        self.styles = nn.ModuleList()
        log_size = int(math.log(opts.stylegan_size, 2))
        self.style_count = 2 * log_size - 2
        for i in range(self.style_count):
            style = GradualStyleBlock(512, 512, 16)
            self.styles.append(style)

        # This corresponds to the inference stage.
        self.progressive_stage = 18

    def forward(self, x):
        x = self.input_layer(x)
        x = self.body(x)

        # get initial w0 from first map2style layer
        w0 = self.styles[0](x)
        w = w0.repeat(self.style_count, 1, 1).permute(1, 0, 2)

        # learn the deltas up to the current stage
        stage = self.progressive_stage
        for i in range(1, min(stage + 1, self.style_count)):
            delta_i = self.styles[i](x)
            w[:, i] += delta_i
        return w
