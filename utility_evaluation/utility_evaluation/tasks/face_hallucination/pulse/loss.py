# ©2024 Sony AI America, Inc.
# All rights reserved.


import torch
import torch.nn as nn
from utility_evaluation.tasks.face_hallucination.utils.bicubic import BicubicDownSample

from typing import Dict, Tuple


class LossBuilder(nn.Module):
    def __init__(self, ref_im: torch.Tensor, loss_str: str, eps: float):
        """Initializes the LossBuilder module.

        Adapted from: https://github.com/adamian98/pulse

        Args:
            ref_im (torch.Tensor): A tensor representing the reference image.
            loss_str (str): A string containing the loss function and its weightage.
            eps (float): A small constant to avoid division by zero.

        Raises:
            ValueError: If `ref_im` dimension 2 is not equal to dimension 3.
            ValueError: If `im_size` * `factor` does not equal 1024.
        """
        super(LossBuilder, self).__init__()
        if ref_im.shape[2] != ref_im.shape[3]:
            raise ValueError(
                f"`ref_im` dimension 2 is {ref_im.shape[2]} "
                f"but dimension 3 is {ref_im.shape[3]}. Both must be "
                f"equal."
            )
        im_size = ref_im.shape[2]
        factor = 1024 // im_size
        if im_size * factor != 1024:
            raise ValueError(
                f"`im_size` * `factor` must equal 1024, but it "
                f"should equal {im_size * factor}"
            )
        self.downsampler = BicubicDownSample(factor=factor)
        self.ref_im = ref_im
        loss_str = loss_str.lower()
        self.parsed_loss = [loss_term.split("*") for loss_term in loss_str.split("+")]
        self.eps = eps

        self.loss_fun_dict = {
            "l2": self._loss_l2,
            "l1": self._loss_l1,
            "geo_cross": self._loss_geocross,
        }

    def _loss_l2(self, gen_im_lr: torch.Tensor, ref_im: torch.Tensor) -> torch.Tensor:
        """Computes the L2 loss between the generated low-resolution image and the
        reference image.

        Args:
            gen_im_lr (torch.Tensor): A tensor representing the generated low-resolution
                image.
            ref_im (torch.Tensor): A tensor representing the reference image.

        Returns:
            torch.Tensor: The L2 loss between the generated low-resolution image and
                the reference image.
        """
        return (gen_im_lr - ref_im).pow(2).mean((1, 2, 3)).clamp(min=self.eps).sum()

    def _loss_l1(self, gen_im_lr: torch.Tensor, ref_im: torch.Tensor) -> torch.Tensor:
        """Computes the L1 loss between the generated low-resolution image and the
        reference image.

        Args:
            gen_im_lr (torch.Tensor): A tensor representing the generated
                low-resolution image.
            ref_im (torch.Tensor): A tensor representing the reference image.

        Returns:
            torch.Tensor: The L1 loss between the generated low-resolution image and
                the reference image.
        """
        return 10 * (
            (gen_im_lr - ref_im).abs().mean((1, 2, 3)).clamp(min=self.eps).sum()
        )

    @staticmethod
    def _loss_geocross(latent: torch.Tensor) -> torch.Tensor:
        """Computes the geodesic distance on sphere to sum pairwise distances of the
        18 vectors.

        Args:
            latent (torch.Tensor): A tensor representing the latent vector.

        Returns:
            torch.Tensor: The geodesic distance on sphere to sum pairwise distances of
                the 18 vectors. If there is only 1 vector, then 0 is returned.
        """
        if latent.shape[1] == 1:
            return torch.Tensor([0.0])
        else:
            x = latent.view(-1, 1, 18, 512)
            y = latent.view(-1, 18, 1, 512)
            a = ((x - y).pow(2).sum(-1) + 1e-9).sqrt()
            b = ((x + y).pow(2).sum(-1) + 1e-9).sqrt()
            d = 2 * torch.atan2(a, b)
            d = ((d.pow(2) * 512).mean((1, 2)) / 8.0).sum()
            return d

    def forward(
        self, latent: torch.Tensor, gen_im: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Calculates the total loss.

        Args:
            latent (torch.Tensor): A numpy array representing the latent space.
            gen_im (torch.Tensor): A numpy array representing the generated image.

        Returns:
            Tuple[torch.Tensor, Dict[str, torch.Tensor]]: A tuple containing the total
                loss and a dictionary of losses for each loss type.
        """
        loss = 0  #: torch.Tensor = torch.tensor([0.0], requires_grad = True, device = 'cuda')
        losses = {}
        for weight, loss_type in self.parsed_loss:
            if loss_type == "l2":
                curr_loss = self._loss_l2(
                    gen_im_lr=self.downsampler(gen_im), ref_im=self.ref_im
                )
            elif loss_type == "l1":
                curr_loss = self._loss_l1(
                    gen_im_lr=self.downsampler(gen_im), ref_im=self.ref_im
                )
            elif loss_type == "geo_cross":
                curr_loss = self._loss_geocross(latent=latent)
            else:
                raise NotImplementedError(f"Loss type {loss_type} not implemented.")

            losses[loss_type] = curr_loss
            loss += float(weight) * curr_loss
        return loss, losses
