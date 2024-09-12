# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
import torch.nn as nn

from inplace_abn import InPlaceABNSync

from typing import Optional


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        abn: nn.Module = InPlaceABNSync,
        dilation: int = 1,
        downsample: Optional[nn.Module] = None,
        multi_grid: int = 1,
    ) -> None:
        """Bottleneck block used in ResNet models.

        Adapted from: https://github.com/deepinsight/insightface/tree/master/
        parsing/dml_csr

        Args:
            inplanes (int): Number of input channels
            planes (int): Number of output channels
            stride (int): Stride of the first convolutional layer. Default is 1.
            abn (nn.Module): Activation function to be used. Default is InPlaceABNSync.
            dilation (int): Dilation rate of the second convolutional layer.
                Default is 1.
            downsample (nn.Module, optional): Downsampling module in the residual
                connection.
                Default is None.
            multi_grid (int): Multiplier for the dilation rate of the second
                convolutional layer. Default is 1.
        """
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = abn(planes)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=dilation * multi_grid,
            dilation=dilation * multi_grid,
            bias=False,
        )
        self.bn2 = abn(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = abn(planes * 4)
        self.relu = nn.ReLU(inplace=False)
        self.relu_inplace = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.dilation = dilation
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the bottleneck block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        out = self.relu_inplace(out)

        return out
