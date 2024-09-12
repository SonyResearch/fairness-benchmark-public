# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
import torch.nn.functional as F
import torch.nn as nn

from inplace_abn import InPlaceABNSync

from typing import Tuple


class Parsing(nn.Module):
    def __init__(
        self,
        in_plane1: int,
        in_plane2: int,
        num_classes: int,
        abn: nn.Module = InPlaceABNSync,
    ):
        """Initialize the Parsing module.

        Adapted from: https://github.com/deepinsight/insightface/tree/master/
        parsing/dml_csr

        Args:
            in_plane1 (int): Number of input channels for conv1.
            in_plane2 (int): Number of input channels for conv2.
            num_classes (int): Number of output classes.
            abn (nn.Module): Activation normalization function to use.
                Default is InPlaceABNSync.
        """
        super(Parsing, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_plane1, 256, kernel_size=1, padding=0, dilation=1, bias=False),
            abn(256),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_plane2,
                48,
                kernel_size=1,
                stride=1,
                padding=0,
                dilation=1,
                bias=False,
            ),
            abn(48),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=1, padding=0, dilation=1, bias=False),
            abn(256),
            nn.Conv2d(256, 256, kernel_size=1, padding=0, dilation=1, bias=False),
            abn(256),
        )
        self.conv4 = nn.Conv2d(
            256, num_classes, kernel_size=1, padding=0, dilation=1, bias=True
        )

    def forward(
        self, xt: torch.Tensor, xl: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the Parsing module.

        Args:
            xt (torch.Tensor): Input tensor for the first pathway of shape (N, C1, H,
                W).
            xl (torch.Tensor): Input tensor for the second pathway of shape (N, C2, H,
                W).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Segmentation output tensor of shape
                (N, num_classes, H, W) and intermediate tensor x of shape
                (N, 256, H, W).
        """
        _, _, h, w = xl.size()

        xt = F.interpolate(
            self.conv1(xt), size=(h, w), mode="bilinear", align_corners=True
        )
        xl = self.conv2(xl)
        x = torch.cat([xt, xl], dim=1)
        x = self.conv3(x)
        seg = self.conv4(x)
        return seg, x
