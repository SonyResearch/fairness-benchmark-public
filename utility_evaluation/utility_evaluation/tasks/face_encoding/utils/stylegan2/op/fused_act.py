# ©2024 Sony AI America, Inc.
# All rights reserved.

import os

import torch
from torch import nn
from torch.autograd import Function
from torch.utils.cpp_extension import load

from typing import Optional

module_path = os.path.dirname(__file__)
fused = load(
    "fused",
    sources=[
        os.path.join(module_path, "fused_bias_act.cpp"),
        os.path.join(module_path, "fused_bias_act_kernel.cu"),
    ],
)


class FusedLeakyReLUFunctionBackward(Function):
    @staticmethod
    def forward(
        ctx,
        grad_output,
        out,
        negative_slope,
        scale,
    ):
        """Computes the forward pass for the fused leaky ReLU activation function
        with bias.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/op/fused_act.py

        Args:
            ctx (Any): A context object.
            grad_output (torch.Tensor): The gradient of the loss with respect to the
                output of the forward pass.
            out (torch.Tensor): The output tensor of the forward pass.
            negative_slope (float): The slope of the negative part of the activation
                function.
            scale (float): The scaling factor applied to the activation function.

        Returns:
            Tuple of two tensors: The gradient of the loss with respect to the input
                tensor and the gradient of the loss with respect to the bias term.
        """
        ctx.save_for_backward(out)
        ctx.negative_slope = negative_slope
        ctx.scale = scale

        empty = grad_output.new_empty(0)

        grad_input = fused.fused_bias_act(
            grad_output, empty, out, 3, 1, negative_slope, scale
        )

        dim = [0]

        if grad_input.ndim > 2:
            dim += list(range(2, grad_input.ndim))

        grad_bias = grad_input.sum(dim).detach()
        return grad_input, grad_bias

    @staticmethod
    def backward(ctx, gradgrad_input, gradgrad_bias):
        """Computes the backward pass for the fused leaky ReLU activation function
        with bias.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/op/fused_act.py

        Args:
            ctx (Any): A context object.
            gradgrad_input (torch.Tensor): The gradient of the loss with respect to
                the input tensor of the backward pass.
            gradgrad_bias (torch.Tensor): The gradient of the loss with respect to
                the bias term of the backward pass.

        Returns:
            Tuple[torch.Tensor, None, None, None]: The computed gradient of the loss
            with respect to the input tensor, and `None` for the other gradients.
        """
        (out,) = ctx.saved_tensors
        gradgrad_out = fused.fused_bias_act(
            gradgrad_input, gradgrad_bias, out, 3, 1, ctx.negative_slope, ctx.scale
        )
        return gradgrad_out, None, None, None


class FusedLeakyReLUFunction(Function):
    @staticmethod
    def forward(
        ctx,
        input,
        bias,
        negative_slope,
        scale,
    ):
        """Applies the fused leaky ReLU function to the input tensor.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/op/fused_act.py

        Args:
            ctx (Any): A context object.
            input (torch.Tensor): The input tensor.
            bias (torch.Tensor): The bias tensor.
            negative_slope (float): The slope of the negative section of the function.
            scale (float): The scaling factor to be applied.

        Returns:
            torch.Tensor: The output tensor.
        """
        empty = input.new_empty(0)
        out = fused.fused_bias_act(input, bias, empty, 3, 0, negative_slope, scale)
        ctx.save_for_backward(out)
        ctx.negative_slope = negative_slope
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_output):
        """Computes the gradients of the fused leaky ReLU function.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/op/fused_act.py

        Args:
            ctx (Any): A context object.
            grad_output (torch.Tensor): The gradient of the output tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, None, None]: The gradients of the input
                and bias tensors, and None for other arguments.
        """
        (out,) = ctx.saved_tensors

        grad_input, grad_bias = FusedLeakyReLUFunctionBackward.apply(
            grad_output, out, ctx.negative_slope, ctx.scale
        )
        return grad_input, grad_bias, None, None


class FusedLeakyReLU(nn.Module):
    def __init__(
        self, channel: int, negative_slope: float = 0.2, scale: float = 2**0.5
    ):
        """Initializes a FusedLeakyReLU module.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/op/fused_act.py

        Args:
            channel: Number of channels in the input tensor.
            negative_slope: Negative slope coefficient of the activation function.
            scale: Scaling factor applied to the activation function.
        """
        super().__init__()

        self.bias = nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the fused leaky ReLU activation function to the input tensor.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/
        models/stylegan2/op/fused_act.py

        Args:
            x: Input tensor.

        Returns:
            Output tensor after applying the fused leaky ReLU activation function.
        """
        return fused_leaky_relu(x, self.bias, self.negative_slope, self.scale)


def fused_leaky_relu(
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    negative_slope: float = 0.2,
    scale: float = 2**0.5,
) -> torch.Tensor:
    """Applies the fused leaky ReLU activation function to the input tensor.

    Adapted from: https://github.com/omertov/encoder4editing/blob/main/
    models/stylegan2/op/fused_act.py

    Args:
        x (torch.Tensor): Input tensor to apply the activation function to.
        bias (torch.Tensor, optional): Bias tensor. Default is None.
        negative_slope (float, optional): Negative slope coefficient. Default is 0.2.
        scale (float, optional): Scaling factor. Default is sqrt(2).

    Returns:
        torch.Tensor: Output tensor with the activation function applied.
    """
    return FusedLeakyReLUFunction.apply(x, bias, negative_slope, scale)
