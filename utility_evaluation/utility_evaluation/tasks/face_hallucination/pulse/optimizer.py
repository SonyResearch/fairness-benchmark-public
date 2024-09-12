# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
from torch.optim.optimizer import Optimizer
from typing import List, Any, Type, Optional


class SphericalOptimizer(Optimizer):
    """Spherical Optimizer that rescales the gradients to have a constant L2-norm.
    The first two dimensions are used as batch information.

    Adapted from: https://github.com/adamian98/pulse

    Args:
        optimizer (Optimizer): The base optimizer to use for the update step.
        params (List[torch.Tensor]): The parameters to optimize.
        **kwargs (Any): Additional optimizer arguments.
    """

    def __init__(
        self, optimizer: Type[Optimizer], params: List[torch.Tensor], **kwargs: Any
    ):
        self.opt = optimizer(params, **kwargs)
        self.params = params

        with torch.no_grad():
            # Calculate the radii of each parameter tensor
            self.radii = {
                param: (
                    param.pow(2).sum(tuple(range(2, param.ndim)), keepdim=True) + 1e-9
                ).sqrt()
                for param in params
            }

    @torch.no_grad()
    def step(self, closure=None) -> Optional[float]:
        """Performs a single optimization step and rescales the gradients.

        Args:
            closure (callable, optional): A closure that reevaluates the model and
                returns the loss.

        Returns:
            float (optional): The loss value.
        """
        loss = self.opt.step(closure)

        for param in self.params:
            # Rescale the gradients to have a constant L2-norm
            param_norm = (
                param.pow(2).sum(tuple(range(2, param.ndim)), keepdim=True) + 1e-9
            ).sqrt()
            param.data.div_(param_norm)
            param.mul_(self.radii[param])
        return loss
