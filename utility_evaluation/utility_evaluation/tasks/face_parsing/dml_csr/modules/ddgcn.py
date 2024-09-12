# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
import torch.nn.functional as F
import torch.nn as nn

from inplace_abn import InPlaceABNSync


class SpatialGCN(nn.Module):
    def __init__(self, plane: int, abn: nn.Module = InPlaceABNSync) -> None:
        """Initializes the SpatialGCN module.

        Adapted from: https://github.com/deepinsight/insightface/tree/master/
        parsing/dml_csr

        Args:
            plane (int): Number of input and output channels.
            abn (nn.Module): Activation function. Default is InPlaceABNSync.
        """
        super(SpatialGCN, self).__init__()
        inter_plane = plane // 2
        self.node_k = nn.Conv2d(plane, inter_plane, kernel_size=1)
        self.node_v = nn.Conv2d(plane, inter_plane, kernel_size=1)
        self.node_q = nn.Conv2d(plane, inter_plane, kernel_size=1)

        self.conv_wg = nn.Conv1d(inter_plane, inter_plane, kernel_size=1, bias=False)
        self.bn_wg = nn.BatchNorm1d(inter_plane)
        self.softmax = nn.Softmax(dim=2)

        self.out = nn.Sequential(
            nn.Conv2d(inter_plane, plane, kernel_size=1), abn(plane)
        )

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Performs a forward pass of the SpatialGCN module.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height,
                width).

        Returns:
            torch.Tensor: the output tensor, of shape (batch_size, channels, height,
                width).
        """
        # b, c, h, w = x.size()
        node_k = self.node_k(x)
        node_v = self.node_v(x)
        node_q = self.node_q(x)
        b, c, h, w = node_k.size()
        node_k = node_k.view(b, c, -1).permute(0, 2, 1)
        node_q = node_q.view(b, c, -1)
        node_v = node_v.view(b, c, -1).permute(0, 2, 1)
        # a = k * q
        # av = k * q * v
        # avw = k *(q *v) * w
        av = torch.bmm(node_q, node_v)
        av = self.softmax(av)
        av = torch.bmm(node_k, av)
        av = av.transpose(1, 2).contiguous()
        avw = self.conv_wg(av)
        avw = self.bn_wg(avw)
        avw = avw.view(b, c, h, -1)

        out = self.gamma * self.out(avw) + x
        return out


class DDualGCN(nn.Module):
    def __init__(self, planes: int, abn: nn.Module = InPlaceABNSync, ratio: int = 4):
        """Initializes the DDualGCN module. (Feature GCN with coordinate GCN.)

        Adapted from: https://github.com/deepinsight/insightface/tree/master/
        parsing/dml_csr

        Args:
            planes (int): Number of input channels.
            abn (nn.Module): Activation function. Default is InPlaceABNSync.
            ratio (int): Ratio of input channels to the number of channels in the
                GCN layers. Default is 4.
        """
        super(DDualGCN, self).__init__()

        self.phi = nn.Conv2d(planes, planes // ratio * 2, kernel_size=1, bias=False)
        self.bn_phi = abn(planes // ratio * 2)
        self.theta = nn.Conv2d(planes, planes // ratio, kernel_size=1, bias=False)
        self.bn_theta = abn(planes // ratio)

        #  Interaction Space
        #  Adjacency Matrix: (-)A_g
        self.conv_adj = nn.Conv1d(
            planes // ratio, planes // ratio, kernel_size=1, bias=False
        )
        self.bn_adj = nn.BatchNorm1d(planes // ratio)

        #  State Update Function: W_g
        self.conv_wg = nn.Conv1d(
            planes // ratio * 2, planes // ratio * 2, kernel_size=1, bias=False
        )
        self.bn_wg = nn.BatchNorm1d(planes // ratio * 2)

        #  last fc
        self.conv3 = nn.Conv2d(planes // ratio * 2, planes, kernel_size=1, bias=False)
        self.bn3 = abn(planes)

        self.local = nn.Sequential(
            nn.Conv2d(
                planes, planes, 3, groups=planes, stride=2, padding=1, bias=False
            ),
            abn(planes),
            nn.Conv2d(
                planes, planes, 3, groups=planes, stride=2, padding=1, bias=False
            ),
            abn(planes),
            nn.Conv2d(
                planes, planes, 3, groups=planes, stride=2, padding=1, bias=False
            ),
            abn(planes),
        )
        self.gcn_local_attention = SpatialGCN(planes, abn)

        self.final = nn.Sequential(
            nn.Conv2d(planes * 2, planes, kernel_size=1, bias=False), abn(planes)
        )

        self.gamma1 = nn.Parameter(torch.zeros(1))

    def to_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """Reshapes input tensor into a 3D tensor.

        Args:
            x (torch.Tensor): Input tensor to reshape.

        Returns:
            torch.Tensor: Reshaped tensor.
        """
        n, c, h, w = x.size()
        x = x.view(n, c, -1)
        return x

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Forward pass of the DDualGCN module.

        Args:
            feat (torch.Tensor): Input tensor of shape (N, C, H, W).

        Returns:
            torch.Tensor: Output tensor of shape (N, C, H, W).
        """
        # # # # Local # # # #
        x = feat
        local = self.local(feat)
        local = self.gcn_local_attention(local)
        local = F.interpolate(
            local, size=x.size()[2:], mode="bilinear", align_corners=True
        )
        spatial_local_feat = x * local + x

        # # # # Projection Space # # # #
        x_sqz, b = x, x

        x_sqz = self.phi(x_sqz)
        x_sqz = self.bn_phi(x_sqz)
        x_sqz = self.to_matrix(x_sqz)

        b = self.theta(b)
        b = self.bn_theta(b)
        b = self.to_matrix(b)

        # Project
        z_idt = torch.matmul(x_sqz, b.transpose(1, 2))  # channel

        # # # # Interaction Space # # # #
        z = z_idt.transpose(1, 2).contiguous()

        z = self.conv_adj(z)
        z = self.bn_adj(z)

        z = z.transpose(1, 2).contiguous()
        # Laplacian smoothing: (I - A_g)Z => Z - A_gZ
        z += z_idt

        z = self.conv_wg(z)
        z = self.bn_wg(z)

        # # # # Re-projection Space # # # #
        # Re-project
        y = torch.matmul(z, b)

        n, _, h, w = x.size()
        y = y.view(n, -1, h, w)

        y = self.conv3(y)
        y = self.bn3(y)

        # g_out = x + y
        # g_out = F.relu_(x+y)
        g_out = self.gamma1 * y + x

        # cat or sum, nearly the same results
        out = self.final(torch.cat((spatial_local_feat, g_out), 1))
        return out


class DDualGCNHead(nn.Module):
    def __init__(
        self, inplanes: int, interplanes: int, abn: nn.Module = InPlaceABNSync
    ):
        """Initializes the DDualGCNHead module.

        Adapted from: https://github.com/deepinsight/insightface/tree/master/
        parsing/dml_csr

        Args:
            inplanes (int): Number of input channels.
            interplanes (int): Number of intermediate channels.
            abn (nn.Module): Activation function. Default is InPlaceABNSync.
        """
        super(DDualGCNHead, self).__init__()
        self.conva = nn.Sequential(
            nn.Conv2d(inplanes, interplanes, 3, padding=1, bias=False), abn(interplanes)
        )
        self.dualgcn = DDualGCN(interplanes, abn)
        self.convb = nn.Sequential(
            nn.Conv2d(interplanes, interplanes, 3, padding=1, bias=False),
            abn(interplanes),
        )

        self.bottleneck = nn.Sequential(
            nn.Conv2d(
                inplanes + interplanes,
                interplanes,
                kernel_size=3,
                padding=1,
                dilation=1,
                bias=False,
            ),
            abn(interplanes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes the forward pass of the DDualGCNHead module.

        Args:
            x (torch.Tensor): Input tensor of shape (N, C, H, W).

        Returns:
            torch.Tensor: Output tensor of shape (N, C, H, W).
        """
        output = self.conva(x)
        output = self.dualgcn(output)
        output = self.convb(output)
        output = self.bottleneck(torch.cat([x, output], 1))
        return output
