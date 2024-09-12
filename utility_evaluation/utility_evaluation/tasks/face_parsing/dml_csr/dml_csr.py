# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
import torch.nn as nn
from inplace_abn import InPlaceABNSync

from utility_evaluation.tasks.face_parsing.dml_csr.modules.ddgcn import DDualGCNHead
from utility_evaluation.tasks.face_parsing.dml_csr.modules.parsing import Parsing
from utility_evaluation.tasks.face_parsing.dml_csr.modules.edges import Edges
from utility_evaluation.tasks.face_parsing.dml_csr.modules.bottleneck import Bottleneck

from typing import Union, Tuple, Type


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """Initializes a 3x3 convolutional layer with padding = 1.

    Adapted from: https://github.com/deepinsight/insightface/tree/master/parsing/dml_csr

    Args:
        in_planes (int): Number of input channels.
        out_planes (int): Number of output channels.
        stride (int, optional): stride of the convolution. Default is 1.

    Returns:
        nn.Conv2d: Convolutional layer with the specified parameters.
    """
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
    )


class DML_CSR(nn.Module):
    def __init__(
        self, num_classes: int, abn: nn.Module = InPlaceABNSync, trained: bool = True
    ):
        """Decoupled Multi-task Learning with Cyclical Self-Regulation for Face Parsing
        Paper: https://arxiv.org/abs/2203.14448

        Adapted from: https://github.com/deepinsight/insightface/tree/master/
        parsing/dml_csr

        Args:
            num_classes (int): Number of output classes.
            abn (nn.Module): Activation function to use. Default is InPlaceABNSync.
            trained (bool): Whether to use pre-trained weights.
                Default is True.
        """
        super().__init__()
        self.inplanes = 128
        self.is_trained = trained

        self.conv1 = conv3x3(3, 64, stride=2)
        self.bn1 = abn(64)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv2 = conv3x3(64, 64)
        self.bn2 = abn(64)
        self.relu2 = nn.ReLU(inplace=False)
        self.conv3 = conv3x3(64, 128)
        self.bn3 = abn(128)
        self.relu3 = nn.ReLU(inplace=False)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layers = [3, 4, 23, 3]
        self.abn = abn
        strides = [1, 2, 1, 1]
        dilations = [1, 1, 1, 2]

        self.layer1 = self._make_layer(
            Bottleneck, 64, self.layers[0], stride=strides[0], dilation=dilations[0]
        )
        self.layer2 = self._make_layer(
            Bottleneck, 128, self.layers[1], stride=strides[1], dilation=dilations[1]
        )
        self.layer3 = self._make_layer(
            Bottleneck, 256, self.layers[2], stride=strides[2], dilation=dilations[2]
        )
        self.layer4 = self._make_layer(
            Bottleneck,
            512,
            self.layers[3],
            stride=strides[3],
            dilation=dilations[3],
            multi_grid=(1, 1, 1),
        )
        # Context Aware
        self.context = DDualGCNHead(2048, 512, abn)
        self.layer6 = Parsing(512, 256, num_classes, abn)
        # edge
        if self.is_trained:
            self.edge_layer = Edges(abn, out_fea=num_classes)

    @staticmethod
    def _generate_multi_grid(idx: int, grids: Union[int, Tuple[int, ...]]) -> int:
        """Generates a dilation rate for a given layer index based on the provided
        multi-grid configuration.

        Args:
            idx (int): Index of the layer for which to generate the dilation rate.
            grids (Union[int, Tuple[int, ...]]): A single integer dilation rate or a
                tuple of dilation rates.

        Returns:
            int: The dilation rate for the given layer index.
        """
        if isinstance(grids, tuple):
            return grids[idx % len(grids)]
        else:
            return 1

    def _make_layer(
        self,
        block: Type[Bottleneck],
        planes: int,
        blocks: int,
        stride: int = 1,
        dilation: int = 1,
        multi_grid: Union[int, Tuple[int, ...]] = 1,
    ) -> nn.Module:
        """Creates a sequence of bottleneck layers

        Args:
            block (nn.Module): Block to use in the bottleneck layer
            planes (int): Number of output channels for the convolutional layers
            blocks (int): Number of blocks to create in this layer
            stride (int, optional): Stride for the convolutional layer. Default is 1.
            dilation (int, optional): Dilation rate for the convolutional layer.
                Default is 1.
            multi_grid (Union[int, Tuple[int, ...]]): The multiplier for the
                dilation rate. Default is 1.

        Returns:
            nn.Module: A sequence of bottleneck layers
        """
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                self.abn(planes * block.expansion, affine=True),
            )

        layers = [
            block(
                self.inplanes,
                planes,
                stride,
                abn=self.abn,
                dilation=dilation,
                downsample=downsample,
                multi_grid=self._generate_multi_grid(0, multi_grid),
            )
        ]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    abn=self.abn,
                    dilation=dilation,
                    multi_grid=self._generate_multi_grid(i, multi_grid),
                )
            )

        return nn.Sequential(*layers)

    def forward(
        self, x: torch.Tensor
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Forward pass of the model.

        Args:
            x (torch.Tensor): Input tensor to the model.

        Returns:
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
                If 'is_trained' is True, returns a tuple containing:
                    - seg (torch.Tensor): Semantic segmentation map.
                    - binary_edge (torch.Tensor): Binary edge map.
                    - semantic_edge (torch.Tensor): Semantic edge map.
                Otherwise, returns the semantic segmentation map.
        """
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x1 = self.relu3(self.bn3(self.conv3(x)))
        x = self.maxpool(x1)
        x2 = self.layer1(x)  # 119 x 119
        x3 = self.layer2(x2)  # 60 x 60
        x4 = self.layer3(x3)  # 60 x 60
        x5 = self.layer4(x4)  # 60 x 60
        x = self.context(x5)
        seg, x = self.layer6(x, x2)

        if self.is_trained:
            binary_edge, semantic_edge, edge_fea = self.edge_layer(x2, x3, x4)
            return seg, binary_edge, semantic_edge
        return seg
