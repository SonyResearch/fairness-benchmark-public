# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
import torch.nn.functional as F
import torch.nn as nn

from inplace_abn import InPlaceABNSync

from typing import Optional, List, Tuple


class Edges(nn.Module):
    def __init__(
        self,
        abn: nn.Module = InPlaceABNSync,
        in_fea: Optional[List[int]] = None,
        mid_fea: int = 256,
        out_fea: int = 2,
    ):
        """Initializes the Edges module.

        Adapted from: https://github.com/deepinsight/insightface/tree/master/
        parsing/dml_csr

        Args:
            abn (nn.Module): Activation function. Default is InPlaceABNSync.
            in_fea (List[int], optional): List of input feature dimensions for each
                pathway. Default is [256, 512, 1024].
            mid_fea (int): Number of output channels for intermediate convolutions.
                Default is 256.
            out_fea (int): Number of output channels for final convolutions. Default
                is 2.
        """
        super(Edges, self).__init__()

        if in_fea is None:
            in_fea = [256, 512, 1024]

        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_fea[0], mid_fea, kernel_size=1, padding=0, dilation=1, bias=False
            ),
            abn(mid_fea),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_fea[1], mid_fea, kernel_size=1, padding=0, dilation=1, bias=False
            ),
            abn(mid_fea),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(
                in_fea[2], mid_fea, kernel_size=1, padding=0, dilation=1, bias=False
            ),
            abn(mid_fea),
        )
        self.conv4 = nn.Conv2d(
            mid_fea, out_fea, kernel_size=3, padding=1, dilation=1, bias=True
        )
        self.conv5_b = nn.Conv2d(
            out_fea * 3, 2, kernel_size=1, padding=0, dilation=1, bias=True
        )
        self.conv5 = nn.Conv2d(
            out_fea * 3, out_fea, kernel_size=1, padding=0, dilation=1, bias=True
        )

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass of the Edges module.

        Args:
            x1 (torch.Tensor): Input tensor for the first pathway of shape (N, C1, H,
                W).
            x2 (torch.Tensor): Input tensor for the second pathway of shape (N, C2, H,
                W).
            x3 (torch.Tensor): Input tensor for the third pathway of shape (N, C3, H,
                W).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Binary edge tensor of
                shape (N, 2, H, W), semantic edge tensor of shape (N, out_fea, H, W),
                and edge feature tensor of shape (N, 3 * mid_fea, H, W).
        """
        _, _, h, w = x1.size()

        edge1_fea = self.conv1(x1)
        edge1 = self.conv4(edge1_fea)
        edge2_fea = self.conv2(x2)
        edge2 = self.conv4(edge2_fea)
        edge3_fea = self.conv3(x3)
        edge3 = self.conv4(edge3_fea)

        edge2_fea = F.interpolate(
            edge2_fea, size=(h, w), mode="bilinear", align_corners=True
        )
        edge3_fea = F.interpolate(
            edge3_fea, size=(h, w), mode="bilinear", align_corners=True
        )
        edge2 = F.interpolate(edge2, size=(h, w), mode="bilinear", align_corners=True)
        edge3 = F.interpolate(edge3, size=(h, w), mode="bilinear", align_corners=True)

        edge = torch.cat([edge1, edge2, edge3], dim=1)
        edge_fea = torch.cat([edge1_fea, edge2_fea, edge3_fea], dim=1)
        semantic_edge = self.conv5(edge)
        binary_edge = self.conv5_b(edge)

        return binary_edge, semantic_edge, edge_fea
