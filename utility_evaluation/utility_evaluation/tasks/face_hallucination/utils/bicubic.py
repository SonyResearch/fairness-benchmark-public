# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
import torch.nn as nn
from torch.nn import functional as F

from typing import Union


class BicubicDownSample(nn.Module):
    def __init__(
        self, factor: int = 4, cuda: bool = True, padding: str = "reflect"
    ) -> None:
        """Initialize the BicubicDownSample module.

        Adapted from: https://github.com/adamian98/pulse

        Args:
            factor (int): Downsampling factor.
            cuda (bool): Whether to use GPU.
            padding (str): Type of padding to apply.
        """
        super().__init__()
        self.factor = factor
        size = factor * 4
        k = torch.tensor(
            [
                self.bicubic_kernel(
                    (i - torch.floor(torch.tensor(size / 2)) + 0.5) / factor
                )
                for i in range(size)
            ],
            dtype=torch.float32,
        )
        k = k / torch.sum(k)
        k1 = torch.reshape(k, shape=(1, 1, size, 1))
        self.k1 = torch.cat([k1, k1, k1], dim=0)
        k2 = torch.reshape(k, shape=(1, 1, 1, size))
        self.k2 = torch.cat([k2, k2, k2], dim=0)
        self.cuda_str = ".cuda" if cuda else ""
        self.padding = padding
        for param in self.parameters():
            param.requires_grad = False

    @staticmethod
    def bicubic_kernel(x: torch.Tensor, a: float = -0.50) -> Union[torch.Tensor, float]:
        """Compute the bicubic kernel for a given tensor x.

        Args:
            x (torch.Tensor): Input tensor.
            a (float): Parameter for bicubic kernel function.

        Returns:
            torch.Tensor or float: Output tensor with bicubic kernel applied.
        """
        abs_x = torch.abs(x)
        if abs_x <= 1.0:
            return (
                (a + 2.0) * torch.pow(abs_x, 3.0)
                - (a + 3.0) * torch.pow(abs_x, 2.0)
                + 1
            )
        elif 1.0 < abs_x < 2.0:
            return (
                a * torch.pow(abs_x, 3)
                - 5.0 * a * torch.pow(abs_x, 2.0)
                + 8.0 * a * abs_x
                - 4.0 * a
            )
        else:
            return 0.0

    def forward(
        self,
        x: torch.Tensor,
        nhwc: bool = False,
        clip_round: bool = False,
        byte_output: bool = False,
    ) -> torch.Tensor:
        """Forward pass of the BicubicDownSample module.

        Args:
            x (torch.Tensor): Input tensor to be downsampled.
            nhwc (bool): Whether the input tensor is in NHWC format. Default is False.
            clip_round (bool): Whether to clip the output tensor values between 0.0
                and 255.0. Default is False.
            byte_output (bool): Whether to return the output tensor as a ByteTensor.
                Default is False.

        Returns:
            torch.Tensor: The downsampled tensor.
        """
        filter_height = self.factor * 4
        filter_width = self.factor * 4
        stride = self.factor

        pad_along_height = max(filter_height - stride, 0)
        pad_along_width = max(filter_width - stride, 0)
        filters1 = self.k1.type(f"torch{self.cuda_str}.FloatTensor")
        filters2 = self.k2.type(f"torch{self.cuda_str}.FloatTensor")

        # Compute actual padding values for each side.
        pad_top = pad_along_height // 2
        pad_bottom = pad_along_height - pad_top
        pad_left = pad_along_width // 2
        pad_right = pad_along_width - pad_left

        # apply mirror padding
        if nhwc:
            # NHWC to NCHW
            x = torch.transpose(torch.transpose(x, 2, 3), 1, 2)

        # Downscaling performed by 1-d convolution.
        x = F.pad(x, (0, 0, pad_top, pad_bottom), self.padding)
        x = F.conv2d(input=x, weight=filters1, stride=(stride, 1), groups=3)
        if clip_round:
            x = torch.clamp(torch.round(x), 0.0, 255.0)

        x = F.pad(x, (pad_left, pad_right, 0, 0), self.padding)
        x = F.conv2d(input=x, weight=filters2, stride=(1, stride), groups=3)
        if clip_round:
            x = torch.clamp(torch.round(x), 0.0, 255.0)

        if nhwc:
            x = torch.transpose(torch.transpose(x, 1, 3), 1, 2)
        if byte_output:
            return x.to(torch.uint8)
        else:
            return x
