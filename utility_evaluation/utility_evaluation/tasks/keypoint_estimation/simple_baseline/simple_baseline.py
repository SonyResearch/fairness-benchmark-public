# ©2024 Sony AI America, Inc.
# All rights reserved.


import torch
import torch.nn as nn

from utility_evaluation.tasks.keypoint_estimation.hrnet.hrnet import Bottleneck

from typing import Dict, Any, Type, List, Tuple, Optional

BN_MOMENTUM = 0.1


class PoseResNet(nn.Module):
    def __init__(self, block: Type[Bottleneck], layers: List[int], cfg: Dict[str, Any]):
        """PoseResNet model.

        Adapted from: https://github.com/microsoft/human-pose-estimation.pytorch

        Args:
            block (Type[Bottleneck]): Block type for the layers.
            layers (List[int]): List of layer configurations.
            cfg (Dict[str, Any]): Configuration dictionary.
        """
        self.inplanes = 64
        extra = cfg["MODEL"]["EXTRA"]
        self.deconv_with_bias = extra["DECONV_WITH_BIAS"]

        super(PoseResNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # used for deconv layers
        self.deconv_layers = self._make_deconv_layer(
            extra["NUM_DECONV_LAYERS"],
            extra["NUM_DECONV_FILTERS"],
            extra["NUM_DECONV_KERNELS"],
        )

        self.final_layer = nn.Conv2d(
            in_channels=extra["NUM_DECONV_FILTERS"][-1],
            out_channels=cfg["MODEL"]["NUM_JOINTS"],
            kernel_size=extra["FINAL_CONV_KERNEL"],
            stride=1,
            padding=1 if extra["FINAL_CONV_KERNEL"] == 3 else 0,
        )

    def _make_layer(
        self, block: Type[Bottleneck], planes: int, blocks: int, stride: int = 1
    ) -> nn.Sequential:
        """Make a layer using the specified block.

        Args:
            block (Type[Bottleneck]): Block type.
            planes (int): Number of planes.
            blocks (int): Number of blocks.
            stride (int, optional): Stride value. Defaults to 1.

        Returns:
            nn.Sequential: Layer module.
        """
        downsample = None
        expansion = block(self.inplanes, planes).expansion
        if stride != 1 or self.inplanes != planes * expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * expansion, momentum=BN_MOMENTUM),
            )

        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    @staticmethod
    def _get_deconv_cfg(deconv_kernel: int) -> Tuple[int, int, int]:
        """Get deconvolution configuration.

        Args:
            deconv_kernel (int): Deconvolution kernel size.

        Returns:
            Tuple[int, int, int]: Deconvolution kernel, padding, and output padding.
        """
        padding: Optional[int] = None
        output_padding: Optional[int] = None
        if deconv_kernel == 4:
            padding = 1
            output_padding = 0
        elif deconv_kernel == 3:
            padding = 1
            output_padding = 1
        elif deconv_kernel == 2:
            padding = 0
            output_padding = 0

        if padding is None:
            raise ValueError("padding is None")
        if output_padding is None:
            raise ValueError("output_padding is None")
        return deconv_kernel, padding, output_padding

    def _make_deconv_layer(
        self, num_layers: int, num_filters: List[int], num_kernels: List[int]
    ) -> nn.Sequential:
        """Create a sequence of deconvolutional layers.

        Args:
            num_layers (int): Number of deconvolutional layers.
            num_filters (List[int]): List of numbers of filters for each layer.
            num_kernels (List[int]): List of kernel sizes for each layer.

        Returns:
            nn.Sequential: Sequence of deconvolutional layers.
        """
        if num_layers != len(num_filters):
            raise ValueError(
                f"num_deconv_layers = {num_layers} is different "
                f"len(num_deconv_filters) = {len(num_filters)}"
            )
        if num_layers != len(num_kernels):
            raise ValueError(
                f"num_deconv_layers = {num_layers} is different "
                f"len(num_deconv_filters) = {len(num_kernels)}"
            )

        layers: List[nn.Module] = []
        for i in range(num_layers):
            kernel, padding, output_padding = self._get_deconv_cfg(num_kernels[i])

            planes = num_filters[i]
            layers.append(
                nn.ConvTranspose2d(
                    in_channels=self.inplanes,
                    out_channels=planes,
                    kernel_size=kernel,
                    stride=2,
                    padding=padding,
                    output_padding=output_padding,
                    bias=self.deconv_with_bias,
                )
            )
            layers.append(nn.BatchNorm2d(planes, momentum=BN_MOMENTUM))
            layers.append(nn.ReLU(inplace=True))
            self.inplanes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the PoseResNet.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.deconv_layers(x)
        x = self.final_layer(x)
        return x


def get_pose_net(cfg: Dict[str, Any]) -> PoseResNet:
    """Create and return an instance of PoseResNet (ResNet-152) using the provided
    configuration.

    Adapted from: https://github.com/microsoft/human-pose-estimation.pytorch

    Args:
        cfg (Dict[str, Any]): Configuration.

    Returns:
        PoseResNet: An instance of PoseResNet (ResNet-152).
    """
    return PoseResNet(Bottleneck, [3, 8, 36, 3], cfg)
