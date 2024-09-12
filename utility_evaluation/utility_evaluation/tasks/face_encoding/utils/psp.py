# ©2024 Sony AI America, Inc.
# All rights reserved.

import torch
from torch import nn
from utility_evaluation.tasks.face_encoding.utils.encoders import (
    GradualStyleEncoder,
    Encoder4Editing,
    ProgressiveBackboneEncoder,
    BackboneEncoder,
)
from utility_evaluation.tasks.face_encoding.utils.stylegan2.model import Generator

from collections import OrderedDict
from typing import Dict, Any, Union, Tuple, Optional, List


class pSp(nn.Module):
    """pSp module that combines a pretrained encoder with a StyleGAN generator for
    face image encoding.

    Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/psp.py

    Args:
        opts (Namespace): Object containing the command line arguments.
    """

    def __init__(self, opts, method):
        super(pSp, self).__init__()
        self.opts = opts
        self.method = method

        # Define architecture
        self.encoder = self.set_encoder()
        self.decoder = Generator(opts.stylegan_size, 512, 8, channel_multiplier=2)
        self.face_pool = torch.nn.AdaptiveAvgPool2d((256, 256))

        # Load weights if needed
        self.load_weights()

    @staticmethod
    def get_keys(d: Dict[str, Any], name: str) -> OrderedDict[str, Any]:
        """Utility function to extract keys from a dictionary.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/psp.py
        """
        if "state_dict" in d:
            d = d["state_dict"]
        d_filt = {k[len(name) + 1 :]: v for k, v in d.items() if k[: len(name)] == name}
        ordered_d_filt = OrderedDict(sorted(d_filt.items()))
        return ordered_d_filt

    def set_encoder(
        self,
    ) -> Union[
        GradualStyleEncoder,
        Encoder4Editing,
        ProgressiveBackboneEncoder,
        BackboneEncoder,
    ]:
        """Instantiates the encoder based on the specified model.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/psp.py

        Returns:
            nn.Module: Instantiated encoder module.

        Raises:
            Exception: If the given encoder_type is invalid.
        """
        if self.opts.encoder_type == "GradualStyleEncoder":
            return GradualStyleEncoder(self.opts, 50, "ir_se")
        elif self.opts.encoder_type == "Encoder4Editing":
            return Encoder4Editing(self.opts, 50, "ir_se")
        elif self.opts.encoder_type == "ProgressiveBackboneEncoder":
            return ProgressiveBackboneEncoder(self.opts, 50, "ir_se")
        elif self.opts.encoder_type == "BackboneEncoder":
            return BackboneEncoder(self.opts, 50, "ir_se")
        else:
            raise Exception(f"{self.opts.encoder_type} is not a valid encoders")

    def load_weights(self):
        """Loads the pretrained weights for the encoder and decoder if needed.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/psp.py
        """
        checkpoint = torch.load(self.opts.checkpoint_path, map_location="cpu")

        self.encoder.load_state_dict(
            self.get_keys(checkpoint, "encoder"),
            strict=True if self.method == "restyle" else False,
        )
        self.decoder.load_state_dict(self.get_keys(checkpoint, "decoder"), strict=True)
        self.__load_latent_avg(checkpoint)

    def forward(
        self,
        x: torch.Tensor,
        resize: bool = True,
        latent_mask: Optional[List[int]] = None,
        input_code: bool = False,
        randomize_noise: bool = True,
        inject_latent: Optional[torch.Tensor] = None,
        return_latents: bool = False,
        alpha: Optional[float] = None,
        average_code: bool = False,
        input_is_full: bool = False,
        latent=None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass of the pSp model.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/psp.py

        Args:
            x (torch.Tensor): Input tensor.
            resize (bool): If True, resize the output image.
            latent_mask (List[int], optional): Latent space indices to modify.
            input_code (bool): If True, input is already latent code.
            randomize_noise (bool): If True, add noise in generation process.
            inject_latent (torch.Tensor, optional): Latent codes to inject.
            return_latents (bool): If True, return latent codes.
            alpha (float, optional): Alpha value for injecting latent codes.

        Returns:
            If return_latents is False, returns generated images. Otherwise, returns
                tuple of generated images and latent codes.
        """
        if self.method == "psp":
            if input_code:
                codes = x
            else:
                codes = self.encoder(x)
                # normalize with respect to the center of an average face
                if self.opts.start_from_latent_avg:
                    if codes.ndim == 2:
                        codes = (
                            codes
                            + self.latent_avg.repeat(codes.shape[0], 1, 1)[:, 0, :]
                        )
                    else:
                        codes = codes + self.latent_avg.repeat(codes.shape[0], 1, 1)

            if latent_mask is not None:
                for i in latent_mask:
                    if inject_latent is not None:
                        if alpha is not None:
                            codes[:, i] = (
                                alpha * inject_latent[:, i] + (1 - alpha) * codes[:, i]
                            )
                        else:
                            codes[:, i] = inject_latent[:, i]
                    else:
                        codes[:, i] = 0

            input_is_latent = not input_code
            images, result_latent = self.decoder(
                [codes],
                input_is_latent=input_is_latent,
                randomize_noise=randomize_noise,
                return_latents=return_latents,
            )

            if resize:
                images = self.face_pool(images)

            if return_latents:
                return images, result_latent
            else:
                return images
        elif self.method == "e4e":
            if input_code:
                codes = x
            else:
                codes = self.encoder(x)
                # normalize with respect to the center of an average face
                if self.opts.start_from_latent_avg:
                    if codes.ndim == 2:
                        codes = (
                            codes
                            + self.latent_avg.repeat(codes.shape[0], 1, 1)[:, 0, :]
                        )
                    else:
                        codes = codes + self.latent_avg.repeat(codes.shape[0], 1, 1)

            if latent_mask is not None:
                for i in latent_mask:
                    if inject_latent is not None:
                        if alpha is not None:
                            codes[:, i] = (
                                alpha * inject_latent[:, i] + (1 - alpha) * codes[:, i]
                            )
                        else:
                            codes[:, i] = inject_latent[:, i]
                    else:
                        codes[:, i] = 0

            input_is_latent = not input_code
            images, result_latent = self.decoder(
                [codes],
                input_is_latent=input_is_latent,
                randomize_noise=randomize_noise,
                return_latents=return_latents,
            )

            if resize:
                images = self.face_pool(images)

            if return_latents:
                return images, result_latent
            else:
                return images
        elif self.method == "restyle":
            if input_code:
                codes = x
            else:
                codes = self.encoder(x)
                # residual step
                if x.shape[1] == 6 and latent is not None:
                    # learn error with respect to previous iteration
                    codes = codes + latent
                else:
                    # first iteration is with respect to the avg latent code
                    codes = codes + self.latent_avg.repeat(codes.shape[0], 1, 1)

            if latent_mask is not None:
                for i in latent_mask:
                    if inject_latent is not None:
                        if alpha is not None:
                            codes[:, i] = (
                                alpha * inject_latent[:, i] + (1 - alpha) * codes[:, i]
                            )
                        else:
                            codes[:, i] = inject_latent[:, i]
                    else:
                        codes[:, i] = 0

            if average_code:
                input_is_latent = True
            else:
                input_is_latent = (not input_code) or (input_is_full)

            images, result_latent = self.decoder(
                [codes],
                input_is_latent=input_is_latent,
                randomize_noise=randomize_noise,
                return_latents=return_latents,
            )

            if resize:
                images = self.face_pool(images)

            if return_latents:
                return images, result_latent
            else:
                return images
        else:
            raise NotImplementedError(f"{self.method} not implemented.")

    def __load_latent_avg(self, checkpoint: Dict, repeat: Optional[int] = None) -> None:
        """Loads the latent average from a checkpoint or computes it based on a large
        number of latents.

        Adapted from: https://github.com/omertov/encoder4editing/blob/main/models/psp.py

        Args:
            ckpt (Dict): A dictionary containing the checkpoint.
            repeat (Optional[int]): Number of times to repeat the latent average tensor.
        """
        if "latent_avg" in checkpoint:
            self.latent_avg = checkpoint["latent_avg"].to(self.opts.device)
        elif self.opts.start_from_latent_avg:
            # Compute mean code based on a large number of latents (10,000 here)
            with torch.no_grad():
                self.latent_avg = self.decoder.mean_latent(10000).to(self.opts.device)
        else:
            self.latent_avg = None
        if repeat is not None and self.latent_avg is not None:
            self.latent_avg = self.latent_avg.repeat(repeat, 1)
