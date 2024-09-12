# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
from torch.nn import (
    Conv2d,
    BatchNorm2d,
    PReLU,
    ReLU,
    Sigmoid,
    MaxPool2d,
    AdaptiveAvgPool2d,
    Sequential,
    Module,
)
from typing import NamedTuple, List, Union


class Bottleneck(NamedTuple):
    """A named tuple describing a ResNet block.

    Adapted from: https://github.com/TreB1eN/InsightFace_Pytorch

    Args:
        in_channel (int): Number of input channels.
        depth (int): Depth of the block.
        stride (int): Stride value for the block.
    """

    in_channel: int
    depth: int
    stride: int


def get_block(
    in_channel: int, depth: int, num_units: int, stride: int = 2
) -> List[Bottleneck]:
    """Returns a list of Bottleneck blocks for the ResNet architecture.

    Adapted from: https://github.com/TreB1eN/InsightFace_Pytorch

    Args:
        in_channel (int): Number of input channels.
        depth (int): Depth of the ResNet block.
        num_units (int): Number of units in the ResNet block.
        stride (int): Stride of the ResNet block. Defaults to 2.

    Returns:
        List[Bottleneck]: A list of Bottleneck blocks.
    """
    return [Bottleneck(in_channel, depth, stride)] + [
        Bottleneck(depth, depth, 1) for _ in range(num_units - 1)
    ]


def get_blocks(num_layers: int) -> List[List[Bottleneck]]:
    """Create a list of blocks for the specified number of layers.

    Adapted from: https://github.com/TreB1eN/InsightFace_Pytorch

    Args:
        num_layers (int): Number of layers in the model.

    Returns:
        list: A list of blocks, where each block is a list of Bottleneck objects.
    """
    if num_layers == 50:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=4),
            get_block(in_channel=128, depth=256, num_units=14),
            get_block(in_channel=256, depth=512, num_units=3),
        ]
    elif num_layers == 100:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=13),
            get_block(in_channel=128, depth=256, num_units=30),
            get_block(in_channel=256, depth=512, num_units=3),
        ]
    elif num_layers == 152:
        blocks = [
            get_block(in_channel=64, depth=64, num_units=3),
            get_block(in_channel=64, depth=128, num_units=8),
            get_block(in_channel=128, depth=256, num_units=36),
            get_block(in_channel=256, depth=512, num_units=3),
        ]
    else:
        raise ValueError(
            f"Invalid number of layers: {num_layers}. Must be one of [50, 100, 152]"
        )
    return blocks


class SEModule(Module):
    """Squeeze-and-Excitation (SE) block from https://arxiv.org/abs/1709.01507.

    Adapted from: https://github.com/TreB1eN/InsightFace_Pytorch

    Args:
        channels (int): The number of input channels.
        reduction (int): The reduction ratio for the SE block.
    """

    def __init__(self, channels: int, reduction: int):
        super(SEModule, self).__init__()
        self.avg_pool = AdaptiveAvgPool2d(1)
        self.fc1 = Conv2d(
            channels, channels // reduction, kernel_size=1, padding=0, bias=False
        )
        self.relu = ReLU(inplace=True)
        self.fc2 = Conv2d(
            channels // reduction, channels, kernel_size=1, padding=0, bias=False
        )
        self.sigmoid = Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the Squeeze-and-Excitation (SE) block to the input tensor.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.

        """
        module_input = x
        x = self.avg_pool(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return module_input * x


class bottleneck_IR(Module):
    """Implementation of the bottleneck block used in the ArcFace model.

    Adapted from: https://github.com/TreB1eN/InsightFace_Pytorch

    Args:
        in_channel (int): The number of input channels.
        depth (int): The number of output channels.
        stride (int): The stride of the convolutional layers.
    """

    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super(bottleneck_IR, self).__init__()
        self.shortcut_layer: Union[MaxPool2d, Sequential]
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth),
            )
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            PReLU(depth),
            Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            BatchNorm2d(depth),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass on the input tensor.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.

        """
        shortcut = self.shortcut_layer(x)
        res = self.res_layer(x)
        return res + shortcut


class bottleneck_IR_SE(Module):
    """A ResNet bottleneck block with squeeze-and-excitation module.

    Adapted from: https://github.com/TreB1eN/InsightFace_Pytorch

    Args:
        in_channel (int): Number of channels in the input.
        depth (int): Number of output channels (depth).
        stride (int): Stride used in the shortcut layer.
    """

    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super(bottleneck_IR_SE, self).__init__()
        self.shortcut_layer: Union[MaxPool2d, Sequential]
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth),
            )
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            PReLU(depth),
            Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            BatchNorm2d(depth),
            SEModule(depth, 16),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the bottleneck block with squeeze-and-excitation module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        shortcut = self.shortcut_layer(x)
        res = self.res_layer(x)
        return res + shortcut
