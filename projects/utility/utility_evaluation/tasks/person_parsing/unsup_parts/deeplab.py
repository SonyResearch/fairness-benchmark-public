# Copyright (c) Sony AI Inc.
# All rights reserved.

from argparse import Namespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional, List, Type, Tuple, Dict, Any


class Bottleneck(nn.Module):
    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        dilation: int = 1,
        downsample: Optional[nn.Module] = None,
    ):
        """Bottleneck block for a ResNet model.

        Adapted from: https://github.com/subhc/unsup-parts

        Args:
            inplanes (int): Number of input channels.
            planes (int): Number of output channels.
            stride (int): Stride value for the first convolutional layer. Default is 1.
            dilation (int): Dilation rate for the second convolutional layer. Default
                is 1.
            downsample (nn.Module, optional): Downsampling layer.
        """
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(
            inplanes, planes, kernel_size=1, stride=stride, bias=False
        )  # change
        self.bn1 = nn.BatchNorm2d(planes)
        for i in self.bn1.parameters():
            i.requires_grad = False

        padding = dilation
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,  # change
            padding=padding,
            bias=False,
            dilation=dilation,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        for i in self.bn2.parameters():
            i.requires_grad = False
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        for i in self.bn3.parameters():
            i.requires_grad = False
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the bottleneck block.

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

        out += residual
        out = self.relu(out)

        return out


class ClassifierBlock(nn.Module):
    """ClassifierBlock used in the network to predict class labels.

    Adapted from: https://github.com/subhc/unsup-parts

    Args:
        dilation_series (List[int]): List of dilation rates for convolutional layers.
        padding_series (List[int]): List of padding values for convolutional layers.
        num_classes (int): Number of output classes.
    """

    def __init__(
        self, dilation_series: List[int], padding_series: List[int], num_classes: int
    ):
        super(ClassifierBlock, self).__init__()
        self.conv2d_list = nn.ModuleList()
        for dilation, padding in zip(dilation_series, padding_series):
            self.conv2d_list.append(
                nn.Conv2d(
                    1024,
                    num_classes,
                    kernel_size=3,
                    stride=1,
                    padding=padding,
                    dilation=dilation,
                    bias=True,
                )
            )

        for m in self.conv2d_list:
            m.weight.data.normal_(0, 0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the ClassifierBlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.

        """
        out = self.conv2d_list[0](x)
        for i in range(len(self.conv2d_list) - 1):
            out += self.conv2d_list[i + 1](x)
        return out


class ResNet(nn.Module):
    def __init__(self, block: Type[Bottleneck], layers: List[int], num_classes: int):
        """ResNet model.

        Adapted from: https://github.com/subhc/unsup-parts

        Args:
            block (Type[Bottleneck]): Type of residual block to use, i.e., BottleNeck.
            layers (List[int]): Number of residual blocks in each layer.
            num_classes (int): Number of output classes.
        """
        super(ResNet, self).__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        for i in self.bn1.parameters():
            i.requires_grad = False
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(
            kernel_size=3, stride=2, padding=1, ceil_mode=True
        )  # change
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=1, dilation=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=1, dilation=4)
        self.layer5 = self._make_pred_layer(
            ClassifierBlock, [6, 12, 18, 24], [6, 12, 18, 24], num_classes
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, 0.01)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(
        self,
        block: Type[Bottleneck],
        planes: int,
        blocks: int,
        stride: int = 1,
        dilation: int = 1,
    ) -> nn.Sequential:
        """Creates a sequential layer of blocks for a given ResNet layer.

        Args:
            block (nn.Module): Block class used in the ResNet layers.
            planes (int): Number of output channels for each block.
            blocks (int): Number of blocks to create in the layer.
            stride (int, optional): Stride value for the first block. Default is 1.
            dilation (int, optional): Dilation rate for the blocks. Default is 1.

        Returns:
            nn.Sequential: Sequential layer containing the blocks.
        """
        downsample = None
        if (
            stride != 1
            or self.inplanes != planes * block.expansion
            or dilation == 2
            or dilation == 4
        ):
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = [
            block(
                self.inplanes, planes, stride, dilation=dilation, downsample=downsample
            )
        ]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    @staticmethod
    def _make_pred_layer(
        block: Type[ClassifierBlock],
        dilation_series: List[int],
        padding_series: List[int],
        num_classes: int,
    ) -> nn.Module:
        """Creates a prediction layer for the ResNet.

        Args:
            block (Type[ClassifierBlock]): Block class used for prediction.
            dilation_series (List[int]): List of dilation rates for convolutional
                layers.
            padding_series (List[int]): List of padding values for convolutional
                layers.
            num_classes (int): Number of output classes.

        Returns:
            nn.Module: Prediction layer module.
        """
        return block(dilation_series, padding_series, num_classes)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        """Forward pass of the ResNet.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]: Tuple containing
                instance-level features, part-level features, class predictions,
                and None.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x4 = self.layer4(x)

        # split x4 in half
        c_n = int(x4.shape[1] / 2)
        x4_first = x4[:, :c_n, :, :]
        x4_second = x4[:, c_n:, :, :]
        x5 = self.layer5(x4_second)

        feature_instance = x4_first
        feature_part = F.normalize(x4_second, dim=1)
        return feature_instance, feature_part, x5, None

    def get_1x_lr_params_NOscale(self):
        """Generator that returns all the parameters of the network except for the
        last classification layer.

        For each batchnorm layer, requires_grad is set to False. Therefore, this
        function does not return any batchnorm parameter.

        Yields:
            torch.Tensor: Parameters of the network that require gradients.

        """
        b = [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4]

        for i in range(len(b)):
            for k in b[i].parameters():
                if k.requires_grad:
                    yield k

    def get_10x_lr_params(self):
        """Generator that returns all the parameters for the last layer of the network,
        which performs the classification of pixels into classes.

        Yields:
            torch.Tensor: Parameters of the last layer that require gradients.
        """
        b = [self.layer5.parameters()]

        for j in range(len(b)):
            for i in b[j]:
                yield i

    def optim_parameters(self, args: Namespace) -> List[Dict[str, Any]]:
        """Returns the optimizer parameters for different parameter groups and learning
        rates.

        Args:
            args (Namespace): Arguments containing the learning rate.

        Returns:
            List[Dict[str, Any]]: List of dictionaries containing parameter group
                information with corresponding learning rates.
        """
        return [
            {"params": self.get_1x_lr_params_NOscale(), "lr": args.learning_rate},
            {"params": self.get_10x_lr_params(), "lr": 10 * args.learning_rate},
        ]


def Res50_Deeplab_2branch(num_classes: int = 21) -> nn.Module:
    """Constructs a ResNet-50 based Deeplab network with 2 branches.

    Adapted from: https://github.com/subhc/unsup-parts

    Args:
        num_classes (int): Number of output classes. Default is 21.

    Returns:
        nn.Module: ResNet-50 based Deeplab network with 2 branches.
    """
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes)
